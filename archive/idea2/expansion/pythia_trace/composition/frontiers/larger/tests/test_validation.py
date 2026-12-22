import tempfile
from pathlib import Path
import unittest
from validation import experiment, projections
from transformers import LlamaForCausalLM, LlamaConfig
import torch


class SmallRun(unittest.TestCase):
    def test_tiny_end_to_end_and_masks(self):
        torch.manual_seed(127)
        model = LlamaForCausalLM(LlamaConfig(hidden_size=32, num_hidden_layers=9,
            intermediate_size=40, num_attention_heads=4, head_dim=8,
            num_key_value_heads=2, vocab_size=53, attn_implementation='eager')).eval()
        examples = [dict(doc='d'+str(i), id=str(i), genre='fiction', split='test',
                         tokens=[1,4,7,3,6][:4+i]) for i in range(2)]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            recorded = []
            def seal(data):
                self.assertEqual(len(data),296)
                self.assertTrue(all('actual' not in row for row in data))
                recorded.append(True)
            forecast, scored, soft = experiment(model,examples,'smol',folder,2,seal)
            self.assertEqual(recorded,[True])
            self.assertEqual((len(soft),len(scored)), (8,296))
            self.assertEqual(sum('cross' in r for r in scored),224)
            self.assertEqual(sum('corrected' in r for r in scored),72)
            self.assertTrue(all(f['pred']==r['replay'] for f,r in zip(forecast,scored)))
            self.assertTrue(all('actual' not in f for f in forecast))

    def test_reject_outcomes(self):
        with self.assertRaises(ValueError):
            projections([dict(actual=5)])
