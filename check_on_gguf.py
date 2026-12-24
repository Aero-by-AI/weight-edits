"""Check the methods on real tensors, ONLY READING the GGUF file. Usage: python check_on_gguf.py LIB FILE.gguf..."""
import sys
import time

import gguf
import numpy as np

from weight_edits import edits as ed, ggml, quantize as qu
from weight_edits.recipe import Recipe

lib, files = sys.argv[1], sys.argv[2:]
wanted = ['blk.23.attn_output.weight', 'blk.44.ffn_down_shexp.weight', 'blk.24.ffn_down_exps.weight', 'blk.24.ffn_up_exps.weight',
         'blk.24.ssm_out.weight', 'output.weight']
rng = np.random.default_rng(0)
for a in files:
    for t in gguf.GGUFReader(a).tensors:
        if t.name not in wanted:
            continue
        i0, kind = time.time(), t.tensor_type.name
        raw = t.data[7] if t.data.ndim == 3 else t.data[:4096]        # one expert, or the first rows
        W = gguf.quants.dequantize(np.array(raw), t.tensor_type)
        trip = ggml.round_trip(kind, lib)
        block = gguf.GGML_QUANT_SIZES[t.tensor_type][0]
        back = trip(W)
        print(f'\n{t.name} {kind} {W.shape} block {block}: no edit, comes back equal in {(back == W).mean():.2%}', flush=True)
        if kind == 'Q8_0':
            print('   my q8_0 = GGML:', bool(np.array_equal(qu.q8_0(W), back)))
        u = rng.standard_normal(len(W))
        for name, term in (('remove direction, all columns', ed.remove_direction(W, u, 1)),
                           ('remove direction, 64 columns', ed.remove_direction(W, u, 1, rng.choice(W.shape[1], 64, False)))):
            Recipe('t', 'm', [term]).dose(1)
            D = term.delta()
            bits = []
            for f in (1, 2, 6, 20):
                r = qu.kept(W, D * f, trip, block)
                bits.append(f"x{f}: kept {r['kept']:.2f} noise {r['noise']:.1f}")
            print(f'   {name} ({np.linalg.norm(D) / np.linalg.norm(W):.2%} of the weight):', ' | '.join(bits), flush=True)
        print(f'   {time.time() - i0:.1f} s')
