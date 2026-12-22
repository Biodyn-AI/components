import unittest
import torch

from engine import backend, cast_on_use, run_fractional
from reference import logits
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM


class FractionalTests(unittest.TestCase):
    def test_fraction_reference_and_storage(self):
        for config, decoder in [(LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)]:
            torch.manual_seed(249)
            cfg = config(hidden_size=32, num_hidden_layers=3, intermediate_size=40,
                         num_attention_heads=4, head_dim=8, num_key_value_heads=2,
                         vocab_size=53, attn_implementation='eager')
            model = decoder(cfg).eval()
            for p in model.parameters():
                p.data = p.data.bfloat16().float()
            ids = torch.tensor([[7, 9, 3, 5]])
            edit = [('head', 0, [0, 3]), ('layer', 1, []), ('neuron', 2, [1, 7])]
            base = logits(model, ids, [])
            full = logits(model, ids, edit)
            # Directly reduce the last block's MLP contribution before its projection.
            def cut(module, args):
                x = args[0].clone()
                x[:, -1, [1, 7]] *= .75
                return (x,)
            with model.model.layers[2].mlp.down_proj.register_forward_pre_hook(cut):
                soft = logits(model, ids, [])
            for p in model.parameters():
                p.data = p.data.bfloat16()
            cast_on_use(model)
            seq = ids.tolist()
            context = backend.prepare(model, seq)
            output = run_fractional(model, context, [[edit, edit, [edit[2]]]], [0.,1.,.25])
            for i, expected in enumerate([base,full,soft]):
                torch.testing.assert_close(output[:,i], expected, atol=1e-6, rtol=2e-5)
            self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
            self.assertEqual(output.dtype, torch.float32)

    def test_fixed_later_deletion(self):
        torch.manual_seed(19)
        model = LlamaForCausalLM(LlamaConfig(hidden_size=32, num_hidden_layers=3,
            intermediate_size=40, num_attention_heads=4, head_dim=8,
            num_key_value_heads=2, vocab_size=53, attn_implementation='eager')).eval()
        ids = torch.tensor([[2,7,5,4]])
        state = backend.prepare(model, ids.tolist())
        earlier = ('layer',0,[])
        late = model.model.layers[2]
        for kind, module in [('layer',late), ('neuron',late.mlp.down_proj),
                             ('head',late.self_attn.o_proj)]:
            writes = []
            def capture(m, args, result):
                writes.append((result-args[0] if kind=='layer' else args[0])[:, -1:].clone())
            with module.register_forward_hook(capture):
                logits(model,ids,[])
            def subtract(m,args,out=None):
                a = (out if out is not None else args[0]).clone()
                width = dict(layer=32,head=8,neuron=1)[kind]
                a[:,-1:,:width] -= writes[0][...,:width]
                return a if out is not None else (a,)
            hook = module.register_forward_hook if kind=='layer' else module.register_forward_pre_hook
            with hook(subtract):
                expected = logits(model,ids,[earlier])
            edit = [earlier, (kind,2,[0])]
            actual = run_fractional(model,state,[[[],edit]], [1.,1.], fixed_later=True)
            torch.testing.assert_close(actual[:,1],expected,atol=2e-6,rtol=2e-5)
