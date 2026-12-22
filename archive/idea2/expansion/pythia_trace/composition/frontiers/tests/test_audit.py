"""Audit correctness on synthetic score tables and a tiny random decoder."""
import json
import unittest

import numpy as np
import torch

import audit
from transformers import LlamaConfig, LlamaForCausalLM


class NativeAuditTests(unittest.TestCase):
    def test_strict_winner_and_reversing_near_tie(self):
        scores = np.array([3., 3.004, 1.])
        comparison = audit.compare_token(scores, 0, .002)
        self.assertFalse(comparison['match'])
        self.assertTrue(comparison['near_tie'])
        self.assertAlmostEqual(comparison['gap_error'], .002)
        other = audit.compare_token(scores, 1)
        self.assertTrue(other['match'])
        self.assertIsNone(other['gap_error'])

    def test_raw_letter_and_outside_scores(self):
        # A beats B, but the best non-letter changes the unrestricted result.
        scores = np.array([-3., 0., 1., 1.002, 1.003])
        saved = dict(ab=[[1., 0.], [1.01, .1]], outside=[-3., 1.003])
        comparison = audit.compare_letters(scores, [3, 1], saved, 1)
        self.assertEqual(comparison['native'], [1.002, 0., 1.003])
        self.assertTrue(comparison['ab_match'])
        self.assertFalse(comparison['full_match'])
        self.assertFalse(comparison['match'])
        self.assertAlmostEqual(comparison['max_error'], .1)
        self.assertTrue(comparison['near_tie'])

    def test_active_channels_and_mask_identity(self):
        cfg = LlamaConfig(hidden_size=32, num_hidden_layers=8, num_attention_heads=4,
                          num_key_value_heads=2, intermediate_size=40, vocab_size=53,
                          attn_implementation='eager')
        model = LlamaForCausalLM(cfg).eval()
        ids = torch.tensor([[2, 4, 6, 8]])
        scores, active = audit.ordinary(model, ids)
        with torch.no_grad():
            native = model(ids, output_hidden_states=True)
            block = model.model.layers[0]
            x = block.input_layernorm(native.hidden_states[0])
            positions = model.model.rotary_emb(x, torch.arange(4).unsqueeze(0))
            attn = block.self_attn(x, position_embeddings=positions, attention_mask=None)[0][:, -1]
            y = block.post_attention_layernorm(native.hidden_states[0][:, -1] + attn)
            product = block.mlp.act_fn(block.mlp.gate_proj(y)) * block.mlp.up_proj(y)
        np.testing.assert_allclose(scores, native.logits[0, -1].numpy(), atol=1e-6)
        self.assertEqual(active[0], product.abs().argmax().item())
        self.assertEqual(len(active), 8)
        plan = [('neuron', 0, [active[0]])]
        digest = audit.mask_hash(plan)
        saved = dict(masks={'neuron': [digest]})
        self.assertTrue(audit.same_mask(plan, 'neuron', 0, saved, saved))
        changed = dict(masks={'neuron': ['different']})
        self.assertFalse(audit.same_mask(plan, 'neuron', 0, saved, changed))

    def test_summary_separates_disagreements_from_mask_changes(self):
        checks = [dict(panel='test', stage='joint', match=False, mask_match=True,
                       near_tie=True, gap_error=.003),
                  dict(panel='test', stage='joint', match=True, mask_match=False,
                       near_tie=False, gap_error=.1)]
        summary = audit.summarize(checks)
        self.assertEqual(summary['test']['joint']['comparable'], 1)
        self.assertEqual(summary['test']['joint']['matched'], 0)
        self.assertEqual(summary['test']['joint']['near_tie_misses'], 1)
        json.dumps(summary, allow_nan=False)
