"""Cross-check terminal-only interventions on tiny native decoders."""
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import torch
from transformers.utils import import_utils

# Generation imports optional sklearn even though these forward passes never use it.
# Avoid requiring working scientific extensions in a torch-only test environment.
with patch.multiple(import_utils, _sklearn_available=False, _scipy_available=False):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

import reference


class NativeInterventions(unittest.TestCase):
    ids = torch.tensor([[2, 4, 6, 8], [5, 6, 4, 1]])

    @classmethod
    def setUpClass(cls):
        cls.models = []
        with torch.random.fork_rng():
            torch.manual_seed(390)
            for config, decoder, width in [(LlamaConfig, LlamaForCausalLM, 8),
                                           (Qwen3Config, Qwen3ForCausalLM, 16)]:
                spec = config(hidden_size=32, intermediate_size=40, vocab_size=53,
                              num_hidden_layers=3, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=width, attn_implementation='eager')
                cls.models.append(decoder(spec).eval())

    def test_skip_all_layers_returns_embedding_readout(self):
        for model in self.models:
            with self.subTest(model=model.config.model_type):
                base = model.model
                expected = model.lm_head(base.norm(base.embed_tokens(self.ids[:, -1])))
                skip = [('layer', i, []) for i in range(len(base.layers))]
                torch.testing.assert_close(reference.logits(model, self.ids, skip), expected)

    def test_intermediate_features_and_prefix(self):
        """Read back the actual inputs to each projection, including the prefix."""
        for model in self.models:
            with self.subTest(model=model.config.model_type), ExitStack() as stack:
                first, second, last = model.model.layers
                head_inputs, hidden_inputs, residuals = [], [], []

                def capture_inputs(_, args, output):
                    head_inputs.append(args[0].detach().clone())

                def capture_mlp(_, args, output):
                    hidden_inputs.append(args[0].detach().clone())

                def capture_block(_, args, output):
                    residuals.append((args[0].detach().clone(), output.detach().clone()))

                stack.enter_context(first.self_attn.o_proj.register_forward_hook(capture_inputs))
                stack.enter_context(second.mlp.down_proj.register_forward_hook(capture_mlp))
                stack.enter_context(last.register_forward_hook(capture_block))
                normal = model(self.ids, use_cache=False).logits[:, -1]
                edits = [('head', 0, [0]), ('head', 0, [2, 3]),
                         ('neuron', 1, [7, 9]), ('neuron', 1, [10]), ('layer', 2, [])]
                changed = reference.logits(model, self.ids, edits)
                self.assertFalse(torch.allclose(changed, normal))
                expected_heads = head_inputs[0].unflatten(-1, (4, -1))
                expected_heads[:, -1, [0, 2, 3]] = 0
                torch.testing.assert_close(head_inputs[1], expected_heads.flatten(-2))
                torch.testing.assert_close(hidden_inputs[0][:, :-1], hidden_inputs[1][:, :-1])
                self.assertEqual(hidden_inputs[1][:, -1, [7, 9, 10]].count_nonzero().item(), 0)
                torch.testing.assert_close(residuals[0][1][:, :-1], residuals[1][1][:, :-1])
                # An observer registered before the layer edit sees its unmodified output.
                expected = model.lm_head(model.model.norm(residuals[1][0][:, -1]))
                torch.testing.assert_close(changed, expected)
                torch.testing.assert_close(reference.logits(model, self.ids, []), normal)

    def test_invalid_edits_leave_model_unchanged(self):
        model = self.models[0]
        normal = reference.logits(model, self.ids, [])
        for bad in [('head', 0, [-1]), ('neuron', 1, [40]), ('attn', 1, [0]), ('layer', -1, [])]:
            with self.assertRaises((IndexError, ValueError)):
                reference.logits(model, self.ids, [('head', 0, [1]), bad])
            torch.testing.assert_close(reference.logits(model, self.ids, []), normal)
