"""Reference for the YieldHead causal interrupt classifier."""
import torch
import numpy as np
import json, sys
sys.path.insert(0, '/home/ubuntu/repos/LiquidLilly-stack')
torch.manual_seed(17)
torch.set_grad_enabled(False)
from safetensors.torch import load_file
from liquidlilly.yield_head import YieldHead

y = YieldHead(normalize=True)
y.load_state_dict(load_file('/home/ubuntu/repos/LiquidLilly-stack/liquidlilly1/yield.safetensors'))
y.eval().float()

S = 10  # frames visible (<= 37)
m = torch.randn(1, S, 2048) * 0.4
p = torch.randn(1, S, 2048) * 0.4
h = torch.randn(1, S, 2048) * 0.4
out = y(m, p, h)

d = '/tmp/caramel-ref'
m.numpy().astype('<f4').tofile(f'{d}/yield_in_m.f32')
p.numpy().astype('<f4').tofile(f'{d}/yield_in_p.f32')
h.numpy().astype('<f4').tofile(f'{d}/yield_in_h.f32')
out.detach().float().numpy().astype('<f4').tofile(f'{d}/yield_ref_out.f32')

wm = {}
sd = y.state_dict()
for k, v in sd.items():
    fn = 'yieldw_' + k.replace('.','_') + '.f32'
    v.float().cpu().numpy().astype('<f4').tofile(f'{d}/{fn}')
    wm[k] = {'file': fn, 'shape': list(v.shape)}
json.dump(wm, open(f'{d}/yield_weights_manifest.json','w'), indent=1)
print('yield ref:', out.shape, 'weights:', len(wm))
print('sample keys:', sorted(sd.keys())[:6])
