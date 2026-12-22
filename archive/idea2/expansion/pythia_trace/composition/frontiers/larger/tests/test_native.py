import unittest
import numpy as np
from native import decision


class NativeTest(unittest.TestCase):
    def test_change_near_tie(self):
        r = decision(np.array([2., 2.00001]),0,.0001)
        self.assertFalse(r['match'])
        self.assertAlmostEqual(r['gap_error'],.00009)
        self.assertTrue(r['near_tie'])
        self.assertTrue(decision(np.array([2.,1.]),0)['match'])

    def test_batch_against_native_replays(self):
        import torch
        from native import full_batch
        from reference import logits
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(3191)
        cfg = Qwen3Config(hidden_size=32, intermediate_size=40, num_hidden_layers=3,
            num_attention_heads=4, head_dim=8, num_key_value_heads=2,
            vocab_size=53, attn_implementation='eager')
        model = Qwen3ForCausalLM(cfg).eval()
        ids = torch.tensor([[2,3,7,5]])
        arms = [[],[('layer',0,[]),('layer',2,[])],[('neuron',1,[0,4])],
                [('head',1,[0,3]),('head',2,[1,2])]]
        expected = np.stack([logits(model,ids,a)[0].numpy() for a in arms])
        np.testing.assert_allclose(full_batch(model,ids,arms),expected,rtol=2e-5,atol=2e-6)
