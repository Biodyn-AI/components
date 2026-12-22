import unittest

import torch

from backend import prepare, run_edits
from reference import logits
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM


class FastOracleTest(unittest.TestCase):
    def test_padding_different_interventions_and_full_oracle(self):
        for config, model_cls in [(LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)]:
            torch.manual_seed(319)
            cfg = config(hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                         head_dim=8, num_key_value_heads=2, intermediate_size=40,
                         vocab_size=53, attn_implementation='eager')
            model = model_cls(cfg).eval()
            seqs = [[3, 5, 6, 2, 1], [1, 4, 5]]
            schedules = [
                [[], [('head', 0, [0, 3]), ('head', 2, [1])],
                 [('neuron', 1, [12])], [('layer', 1, [])]],
                [[], [('layer', 0, []), ('layer', 2, [])],
                 [('head', 2, [0]), ('neuron', 0, [0, 21, 33])],
                 [('neuron', 1, [12]), ('neuron', 1, [11])]]]
            state = prepare(model, seqs)
            scores = run_edits(model, state, schedules)
            self.assertEqual(scores.shape, (2, 4, 53))
            self.assertEqual(state.active.shape, (2, 3))
            torch.testing.assert_close(state.clean, scores[:, 0], atol=1e-6, rtol=1e-5)
            for i, ids in enumerate(seqs):
                for j, edits in enumerate(schedules[i]):
                    expected = logits(model, torch.tensor([ids]), edits)[0]
                    torch.testing.assert_close(scores[i, j], expected, atol=1e-6, rtol=1e-5)
