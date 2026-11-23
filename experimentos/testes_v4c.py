"""v4.3.2: o GPTQ em blocos de linhas (gptq_stream.quantizar_linear_em_linhas, usado no lm_head) da os mesmos tensores que
o GPTQ da matriz inteira (gptq_camada.quantizar_linear), com e sem act-order, inclusive com o ultimo bloco incompleto.

  python experimentos/testes_v4c.py
"""
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gptq_camada as G  # noqa: E402
import gptq_stream as S  # noqa: E402

falhas = 0
mx.random.seed(0)
for linhas_tot, ent, bloco in ((5000, 512, 1024), (4096, 1024, 4096), (3000, 256, 700)):
    lin = nn.Linear(ent, linhas_tot, bias=False)
    lin.set_dtype(mx.bfloat16)
    x = mx.random.normal((2048, ent)) * (1 + 3 * mx.random.uniform(shape=(ent,)))
    H = x.T @ x
    mx.eval(lin.parameters(), H)
    for act in (False, True):
        for bits in (3, 4):
            perm = mx.argsort(-mx.diag(H)) if act else None
            ref, n1 = G.quantizar_linear(lin, H + 0, bits, 64, G.fazer_erro(bits), perm=perm)
            out, n2 = S.quantizar_linear_em_linhas(lin, [H + 0], bits, 64, G.fazer_erro(bits), perm, linhas=bloco)
            a = dict(tree_flatten(ref.parameters()))
            b = dict(tree_flatten(out.parameters()))
            ok = a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and np.array_equal(np.array(a[k].astype(mx.float32) if a[k].dtype == mx.bfloat16 else a[k]),
                                                                                    np.array(b[k].astype(mx.float32) if b[k].dtype == mx.bfloat16 else b[k])) for k in a)
            ok &= n1 == n2 and type(out) is type(ref) and out.bits == ref.bits
            print(("PASSOU" if ok else "FALHOU"), f"{linhas_tot}x{ent} blocos de {bloco}, act-order={act}, {bits} bits", flush=True)
            falhas += not ok
print(f"\n{falhas} falha(s)")
sys.exit(1 if falhas else 0)
