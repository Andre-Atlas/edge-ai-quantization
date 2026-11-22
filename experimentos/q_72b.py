"""Q do Qwen2.5-72B (48 janelas) com IC95% (bootstrap pareado, 10 000, semente 0) e veredito de H7 (v4.3, secao 4).

  python experimentos/q_72b.py CONFIG [CONFIG ...]     (ex.: seqact base)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgq_dev import boot_delta, boot_q  # noqa: E402

R = Path(__file__).resolve().parent / "resultados" / "etapa9"
fp = np.load(R / "Qwen2.5-72B-fp-48.npy")
out = ["# Qwen2.5-72B (48 janelas do WikiText-2, 3 bits, grupo 64 = 3,5 bits por peso)", "", f"PPL bf16: {np.exp(fp.mean()):.5f}", ""]
res = {}
for c in sys.argv[1:]:
    arq = R / f"Qwen2.5-72B-{c}-3b-48.npy"
    if not arq.exists():
        continue
    q = np.load(arq)
    res[c] = q
    Q, lo, hi = boot_q(fp, q, np.random.default_rng(0))
    h7 = "corroborada" if lo >= 0.90 else "refutada" if hi < 0.90 else "inconclusiva"
    out.append(f"- {c}: PPL {np.exp(q.mean()):.5f}; **Q = {Q:.4f} (IC95% {lo:.4f}–{hi:.4f})**; H7 com este método: {h7}")
if len(res) == 2:
    a, b = list(res)
    d, lo, hi = boot_delta(res[a], res[b], np.random.default_rng(0))
    out.append(f"- ΔNLL {a} − {b}: {d:+.5f} (IC95% {lo:+.5f} a {hi:+.5f})")
(R / "veredito-72b.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
