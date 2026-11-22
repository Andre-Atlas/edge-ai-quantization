"""GPTQ+ (protocolo-v4.3): quantiza a 3 bits (grupo 64, semente 0, Hessiana fp32) com uma configuracao e avalia a NLL por janela.

  python experimentos/gptq_mais.py --modelo Qwen/Qwen3-0.6B --config seq|act|seqact|base [--papel dev|teste|familia]
Grava a NLL em resultados/gptq-mais/nll/<nome>-<config>.npy e uma linha em resultados/gptq-mais/gptq-mais.csv com Q (IC95%)
e dNLL contra a base GPTQ-fp32 (IC95%; bootstrap pareado, 10 000 reamostragens, semente 0) e o tempo de quantizacao.
Referencias: bf16 e base em resultados/nll/ (v3) quando existem; senao sao medidas aqui (familia Qwen2.5).
O modelo quantizado e apagado depois da avaliacao (so a NLL interessa).
"""
import argparse
import csv
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
PY = RAIZ.parent / ".venv" / "bin" / "python"
SAIDA = RAIZ / "resultados" / "gptq-mais"
NLL_V3 = RAIZ / "resultados" / "nll"
FLAGS = {"base": [], "seq": ["--sequencial"], "act": ["--act-order"], "seqact": ["--sequencial", "--act-order"]}
CAMPOS = ["data", "commit", "papel", "modelo", "config", "ppl", "Q", "Q_ic_inf", "Q_ic_sup", "Q_base", "dNLL_vs_base",
          "dNLL_ic_inf", "dNLL_ic_sup", "tempo_quant_s", "tempo_aval_s"]
sys.path.insert(0, str(RAIZ))
from sgq_dev import boot_delta, boot_q  # noqa: E402


def avaliar(caminho, arq):
    import mlx.core as mx
    from avaliar import nll_por_janela
    from mlx_lm import load
    mx.set_cache_limit(int(1e9))
    modelo, tok = load(str(caminho))
    nll, _ = nll_por_janela(modelo, tok, 2048)
    np.save(arq, nll)
    del modelo
    return nll


def nll_de(nome, config, modelo, papel):
    """NLL por janela de uma configuracao (bf16 = 'fp'); mede se ainda nao existir. Devolve (nll, tempo_quant, tempo_aval)."""
    ref = NLL_V3 / (f"{nome}-fp.npy" if config == "fp" else f"{nome}-gptq_fp32-3b-g64-s0.npy")
    arq = SAIDA / "nll" / f"{nome}-{config}.npy"
    if config in ("fp", "base") and ref.exists():
        return np.load(ref), None, None
    if arq.exists():
        return np.load(arq), None, None
    if config == "fp":
        t = time.time()
        return avaliar(modelo, arq), None, time.time() - t
    dest = RAIZ / "modelos" / "gptq-mais" / f"{nome}-{config}"
    t = time.time()
    subprocess.run([str(PY), str(RAIZ / "gptq_camada.py"), "--model", modelo, "--mlx-path", str(dest), "--bits", "3",
                    "--group-size", "64", "--seed", "0", "--hessiana", "fp32", *FLAGS[config]], check=True)
    tq = time.time() - t
    t = time.time()
    nll = avaliar(dest, arq)
    ta = time.time() - t
    shutil.rmtree(dest, ignore_errors=True)
    return nll, tq, ta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--config", required=True, choices=list(FLAGS))
    ap.add_argument("--papel", default="dev", choices=["dev", "teste", "familia"])
    a = ap.parse_args()
    nome = a.modelo.split("/")[-1]
    (SAIDA / "nll").mkdir(parents=True, exist_ok=True)
    fp, _, _ = nll_de(nome, "fp", a.modelo, a.papel)
    base, tqb, tab = nll_de(nome, "base", a.modelo, a.papel)
    nll, tq, ta = (base, tqb, tab) if a.config == "base" else nll_de(nome, a.config, a.modelo, a.papel)
    rng = np.random.default_rng(0)
    q, qlo, qhi = boot_q(fp, nll, rng)
    d, dlo, dhi = boot_delta(nll, base, rng)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    linha = dict(data=time.strftime("%Y-%m-%d %H:%M"), commit=commit, papel=a.papel, modelo=a.modelo, config=a.config,
                 ppl=round(math.exp(nll.mean()), 5), Q=round(q, 5), Q_ic_inf=round(qlo, 5), Q_ic_sup=round(qhi, 5),
                 Q_base=round(math.exp(fp.mean() - base.mean()), 5), dNLL_vs_base=round(d, 5), dNLL_ic_inf=round(dlo, 5),
                 dNLL_ic_sup=round(dhi, 5), tempo_quant_s=round(tq) if tq else "", tempo_aval_s=round(ta) if ta else "")
    arq = SAIDA / "gptq-mais.csv"
    novo = not arq.exists()
    with arq.open("a", newline="") as f:
        w = csv.DictWriter(f, CAMPOS)
        if novo:
            w.writeheader()
        w.writerow(linha)
    print(linha, flush=True)


if __name__ == "__main__":
    main()
