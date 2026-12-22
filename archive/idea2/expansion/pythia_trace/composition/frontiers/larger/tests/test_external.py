import unittest

import numpy as np
import torch

from external import edit_logits, active_neurons, distribution, sample
from transformers import GPT2Config, GPTNeoXConfig, LlamaConfig, Qwen3Config, AutoModelForCausalLM


class External(unittest.TestCase):
    def test_exact_native_prefix_reuse(self):
        for config in [GPT2Config(n_embd=32, n_head=4, n_layer=2),
                       GPTNeoXConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=2,
                                    intermediate_size=64),
                       LlamaConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=2,
                                   intermediate_size=64, num_key_value_heads=2),
                       Qwen3Config(hidden_size=32, head_dim=8, num_attention_heads=4, num_hidden_layers=2,
                                   intermediate_size=64, num_key_value_heads=2)]:
            config.vocab_size = 100
            config._attn_implementation = 'eager'
            model = AutoModelForCausalLM.from_config(config).eval()
            ids = torch.arange(5)[None]
            active = active_neurons(model, ids)
            self.assertEqual(len(active), 2)
            arms = [[], [('head', 0, [0, 3])], [('neuron', 1, [active[1]])],
                    [('layer', 0, []), ('layer', 1, [])]]
            direct = np.vstack([edit_logits(model, ids, [a]) for a in arms])
            reuse = edit_logits(model, ids, arms, cached=True)
            np.testing.assert_allclose(direct, reuse, atol=1e-5)
            self.assertTrue(all(np.linalg.norm(direct[0]-x)>1e-7 for x in direct[1:]))

    def test_probability_distance(self):
        a = np.log([[.6,.4],[.9,.1]])
        b = np.log([[.6,.4],[.2,.8]])
        np.testing.assert_allclose(distribution(a+1000,b),[0,.7],atol=1e-12)

    def test_prompt(self):
        text = ' '.join(map(str,range(140)))
        self.assertEqual(sample(text).split()[-1], '99')
        self.assertIsNone(sample('short source'))
