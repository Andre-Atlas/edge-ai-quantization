"""Adendo v4.4: Qwen2.5-32B GPTQ+ 4 bits contra o 32B bf16, o 72B GPTQ+ 3 bits e o 32B GPTQ-fp32 3 bits (48 janelas; bootstrap
pareado 10 000, semente 0) e velocidade, se medida. Grava resultados/etapa9/veredito-32b-4b.md."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgq_dev import boot_delta, boot_q  # noqa: E402

R = Path(__file__).resolve().parent / "resultados" / "etapa9"
ld = lambda n: np.load(R / n)
q4, fp = ld("Qwen2.5-32B-seqact-4b-48.npy"), ld("Qwen2.5-32B-fp-48.npy")
Q, lo, hi = boot_q(fp, q4, np.random.default_rng(0))
out = ["# Qwen2.5-32B GPTQ+ (seqact) 4 bits, grupo 64 = 4,5 bits por peso (adendo v4.4; exploratório)", "",
       f"- PPL: 32B bf16 {np.exp(fp.mean()):.5f}; 32B GPTQ+ 4 bits {np.exp(q4.mean()):.5f}",
       f"- **Q contra o 32B bf16 = {Q:.4f} (IC95% {lo:.4f}–{hi:.4f})**", ""]
for nome, arq in [("32B bf16 (~65 GB)", "Qwen2.5-32B-fp-48.npy"), ("72B GPTQ+ 3 bits (~30 GB)", "Qwen2.5-72B-seqact-3b-48.npy"),
                  ("72B GPTQ-fp32 3 bits (~30 GB)", "Qwen2.5-72B-base-3b-48.npy"), ("32B GPTQ-fp32 3 bits (~14 GB)", "Qwen2.5-32B-gptq_fp32-3b-48.npy")]:
    o = ld(arq)
    d, a, b = boot_delta(q4, o, np.random.default_rng(0))
    out.append(f"- ΔNLL 32B-4b − {nome} (PPL {np.exp(o.mean()):.4f}): {d:+.5f} (IC95% {a:+.5f} a {b:+.5f})")
out.append("")
for rot, arq in [("32B GPTQ+ 4 bits", "velocidade-32b-seqact-4b.json"), ("32B GPTQ-fp32 3 bits", "velocidade-32b-gptq_fp32-3b.json")]:
    p = R / arq
    if p.exists():
        v = json.loads(p.read_text())
        out.append(f"- Velocidade {rot}: pesos {v['pesos_gb']:.2f} GB; decodificação {v['decode_tps']:.2f} ± {v['decode_tps_dp']:.2f} tok/s; "
                   f"prefill {v['prefill_tps']:.1f} tok/s; pico MLX {v['pico_mlx_gb']:.2f} GB; disponível mínimo {v['disp_minima_gb']:.2f} GB; "
                   f"swap {v['swap_inicio_gb']:.2f} → {v['swap_fim_gb']:.2f} GB")
    else:
        out.append(f"- Velocidade {rot}: não medida (ver log; abortada ou não executada)")
(R / "veredito-32b-4b.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
