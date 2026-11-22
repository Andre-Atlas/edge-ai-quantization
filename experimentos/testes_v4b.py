"""Regressao do quantizador e do avaliador por streaming (protocolo-v4.2, etapa 9) no Qwen3-0,6B.

  python experimentos/testes_v4b.py DIR_TEMPORARIO
1) gptq_stream.py (3 bits, fp32, semente 0) gera tensores IDENTICOS aos de gptq_camada.py ja medido (modelos/Qwen3-0.6B-gptq_fp32-3b-g64-s0).
2) avaliar_stream.py no bf16 e no quantizado reproduz a NLL por janela salva (resultados/nll), com todas as janelas.
"""
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

R = Path(__file__).resolve().parent
PY = str(R.parent / ".venv" / "bin" / "python")
tmp = Path(sys.argv[1])
tmp.mkdir(parents=True, exist_ok=True)
falhas = []


def checar(nome, ok, det=""):
    print(("PASSOU " if ok else "FALHOU ") + nome + (": " + det if det else ""), flush=True)
    if not ok:
        falhas.append(nome)


q = tmp / "q0.6B"
if not (q / "config.json").exists():
    subprocess.run([PY, str(R / "gptq_stream.py"), "--model", "Qwen/Qwen3-0.6B", "--mlx-path", str(q), "--bits", "3", "--seed", "0",
                    "--hessiana", "fp32"], check=True)
ref = R / "modelos" / "Qwen3-0.6B-gptq_fp32-3b-g64-s0"
ta = {}
for f in ref.glob("model*.safetensors"):
    ta.update(mx.load(str(f)))
tb = {}
for f in q.glob("model-*.safetensors"):
    tb.update(mx.load(str(f)))
ok = set(ta) == set(tb) and all(ta[k].dtype == tb[k].dtype and bool(mx.array_equal(ta[k], tb[k])) for k in ta)
checar("gptq_stream == gptq_camada (tensores identicos)", ok, f"{len(ta)} tensores; so em um lado: {sorted(set(ta) ^ set(tb))[:3]}")

for rot, d, nllref in (("quantizado", q, R / "resultados/nll/Qwen3-0.6B-gptq_fp32-3b-g64-s0.npy"),
                       ("bf16", R / "modelos/Qwen3-0.6B-fp", R / "resultados/nll/Qwen3-0.6B-fp.npy")):
    saida = tmp / f"nll-{rot}.npy"
    subprocess.run([PY, str(R / "avaliar_stream.py"), str(d), "--saida", str(saida), "--janelas", "-1"], check=True)
    a, b = np.load(saida), np.load(nllref)
    checar(f"streaming {rot}: NLL por janela", a.shape == b.shape and np.allclose(a, b, atol=1e-4),
           f"max|dif|={np.abs(a - b).max():.2e}; PPL {np.exp(a.mean()):.5f} vs {np.exp(b.mean()):.5f}")
print(f"\n{len(falhas)} falha(s)" + (f": {falhas}" if falhas else ""))
sys.exit(1 if falhas else 0)
