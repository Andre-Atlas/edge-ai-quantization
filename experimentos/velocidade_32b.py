"""Velocidade de um modelo MLX carregado inteiro (adendo v4.4): avaliar.velocidade (512 tokens de prompt, 128 gerados,
1 aquecimento + 5 rodadas), pico MLX, disponivel minimo e swap antes/depois. Trava: aborta se disponivel < --piso-gb.

  python experimentos/velocidade_32b.py DIRETORIO --saida resultados/etapa9/velocidade-X.json [--piso-gb 1.0]
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gptq_camada as G  # noqa: E402
from avaliar import velocidade  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("modelo")
ap.add_argument("--saida", required=True)
ap.add_argument("--piso-gb", type=float, default=1.0)
a = ap.parse_args()
minimo = [psutil.virtual_memory().available]


def amostrar():
    while True:
        minimo[0] = min(minimo[0], psutil.virtual_memory().available)
        time.sleep(0.25)


threading.Thread(target=amostrar, daemon=True).start()
G.vigiar(a.piso_gb)
mx.set_cache_limit(int(1e9))
from mlx_lm import load  # noqa: E402

out = {"modelo": a.modelo, "disp_inicio_gb": psutil.virtual_memory().available / 1e9, "swap_inicio_gb": psutil.swap_memory().used / 1e9,
       "pesos_gb": sum(f.stat().st_size for f in Path(a.modelo).glob("*.safetensors")) / 1e9}
t0 = time.time()
model, tok = load(a.modelo)
mx.eval(model.parameters())
out["carga_s"] = time.time() - t0
mx.reset_peak_memory()
pre, dec, nmin = velocidade(model, tok)
m = lambda v: sum(v) / len(v)
dp = lambda v: (sum((x - m(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5
out.update(prefill_tps=m(pre), prefill_tps_dp=dp(pre), decode_tps=m(dec), decode_tps_dp=dp(dec), decode_tps_rodadas=dec,
           decode_tokens_min=nmin, pico_mlx_gb=mx.get_peak_memory() / 1e9, disp_minima_gb=minimo[0] / 1e9,
           swap_fim_gb=psutil.swap_memory().used / 1e9)
Path(a.saida).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
