"""Generate reference input/output for the Caramel vocoder + export weights as raw f32."""
import sys, json, struct
import numpy as np
import torch
sys.path.insert(0, '/home/ubuntu/repos/LiquidLilly-stack')
from pathlib import Path

torch.manual_seed(7)

# load vocoder exactly like production but fp32 cpu, no streaming for reference
from liquidlilly.caramel import Vocoder
voc = Vocoder(Path('/home/ubuntu/repos/LiquidLilly-stack/models/caramel/vocoder.safetensors'), [8, 6, 5, 2, 2, 2], device='cpu')

T = 25  # one second of audio worth of patches
patches = torch.randn(1, T, 64) * 0.5
with torch.no_grad():
    out = voc.decode(patches, stream=False)

out_np = out.cpu().float().numpy()
print('output samples:', out_np.shape, 'expected', T * 8*6*5*2*2*2)
print('out max abs', np.abs(out_np).max())

d = '/tmp/caramel-ref'
patches.cpu().float().numpy().astype('<f4').tofile(f'{d}/input_patches.f32')
out_np.astype('<f4').tofile(f'{d}/ref_output.f32')

# export all vocoder weights raw f32 with a json manifest
manifest = {}
for k, v in voc.w.items():
    arr = v.cpu().float().numpy()
    fn = k.replace('.', '_') + '.f32'
    arr.astype('<f4').tofile(f'{d}/{fn}')
    manifest[k] = {'file': fn, 'shape': list(arr.shape)}
json.dump(manifest, open(f'{d}/manifest.json', 'w'), indent=1)
print('exported', len(manifest), 'tensors')

# also export per-stage references for debugging: after in1 conv, after first upsample block
with torch.no_grad():
    x = voc.conv(voc.conv(patches.transpose(1, 2).float(), 'in0.', stream=False), 'in1.', stream=False)
    x.cpu().numpy().astype('<f4').tofile(f'{d}/ref_after_in1.f32')
    print('after in1:', x.shape)
