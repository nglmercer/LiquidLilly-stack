"""Reference for one transformer stack pass (encoder, bidirectional mode) with real weights."""
import torch
import numpy as np
import json, math
torch.manual_seed(3)
torch.set_grad_enabled(False)

w = load = torch.load  # noqa
from safetensors.torch import load_file
w = {k: v.float() for k, v in load_file('/home/ubuntu/repos/LiquidLilly-stack/models/caramel/model.safetensors').items()}

def fuse(w, prefix, parts, target):
    w[prefix+target+'.weight'] = torch.cat([w.pop(prefix+p+'.weight') for p in parts])

MOD = 'feat_encoder.encoder'
N = 12
for i in range(N):
    p = f'{MOD}.layers.{i}.'
    fuse(w, p+'self_attn.', ['q_proj','k_proj','v_proj'], 'qkv')
    fuse(w, p+'mlp.', ['gate_proj','up_proj'], 'gate_up')

W = 1024  # encoder width
S = 8     # test sequence length

cfg = json.load(open('/home/ubuntu/repos/LiquidLilly-stack/models/caramel/config.json'))
b = cfg['backbone']
# rope exactly like production: inv freq scaled by rope_short_factor
index = torch.arange(512)
inv = b['rope_theta'] ** (-torch.arange(64).float() / 64.0) / torch.tensor(b['rope_short_factor'], dtype=torch.float32)
freqs = index[:, None].float() * inv
rope_cos = freqs.cos()[:S]  # [S, 64]
rope_sin = freqs.sin()[:S]

def rotate(x, cos, sin):
    left, right = x.float().chunk(2, -1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).to(x.dtype)

def rms(x, weight):
    return torch.nn.functional.rms_norm(x, (x.size(-1),), weight.float(), eps=1e-5)

def linear(x, weight, bias=None):
    return torch.nn.functional.linear(x, weight.float(), bias)

def stack(x):
    batch, size, _ = x.shape
    cos = rope_cos[:size][None, None]  # broadcast over batch, heads
    sin = rope_sin[:size][None, None]
    for i in range(N):
        p = f'{MOD}.layers.{i}.'
        z = rms(x, w[p+'input_layernorm.weight'])
        qkv = linear(z, w[p+'self_attn.qkv.weight'])
        q, k, v = qkv.view(batch, size, 20, 128).transpose(1, 2).split((16, 2, 2), 1)
        q = rotate(q, cos, sin)
        k = rotate(k, cos, sin)
        z = torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        x = x + linear(z.transpose(1, 2).reshape(batch, size, -1), w[p+'self_attn.o_proj.weight'])
        z = rms(x, w[p+'post_attention_layernorm.weight'])
        g, u = linear(z, w[p+'mlp.gate_up.weight']).chunk(2, -1)
        x = x + linear(torch.nn.functional.silu(g) * u, w[p+'mlp.down_proj.weight'])
    return rms(x, w[MOD+'.norm.weight'])

x = torch.randn(1, S, W) * 0.5
out = stack(x.clone().float())

d = '/tmp/caramel-ref'
x.numpy().astype('<f4').tofile(f'{d}/stack_input.f32')
out.numpy().astype('<f4').tofile(f'{d}/stack_ref_output.f32')
rope_cos.numpy().astype('<f4').tofile(f'{d}/rope_cos.f32')
rope_sin.numpy().astype('<f4').tofile(f'{d}/rope_sin.f32')

# export weights for the 12 layers + final norm
man = {}
def exp(name, tensor):
    fn = 'stack_' + name.replace('.', '_') + '.f32'
    tensor.detach().float().numpy().astype('<f4').tofile(f'{d}/{fn}')
    man[name] = {'file': fn, 'shape': list(tensor.shape)}

for i in range(N):
    p = f'{MOD}.layers.{i}.'
    for t in ['input_layernorm.weight','self_attn.qkv.weight','self_attn.o_proj.weight','post_attention_layernorm.weight','mlp.gate_up.weight','mlp.down_proj.weight']:
        exp(p+t, w[p+t])
exp(MOD+'.norm.weight', w[MOD+'.norm.weight'])
json.dump(man, open(f'{d}/stack_manifest.json','w'), indent=1)
print('ref output shape', out.shape, 'max abs', out.abs().max().item())
print('exported', len(man), 'tensors')
