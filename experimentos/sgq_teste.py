"""TESTE CONGELADO do SGQ (protocolo-v4/v4.1, secao 2.3): roda SO nos modelos de teste (Llama-3.2-3B, Qwen3-4B, SmolLM3-3B),
com os hiperparametros congelados (16 amostras, bits 2,3,4, semente 0; sgq-desenvolvimento.md, secao Congelamento).
Uma execucao por modelo e orcamento (B3 = 3,0 e B35 = 3,5). Veredito H5/H6 em analise_sgq_teste.py.

  python experimentos/sgq_teste.py --modelo Qwen/Qwen3-0.6B --orcamento-bits 3.0 [--amostras-sens 16] [--rotulo base]

Gera o modelo com sgq.py (experimentos/modelos/dev-sgq/), avalia SO a perplexidade do WikiText-2 (mesmas janelas de 2048 tokens
da v2; sem tarefas lm-eval), grava a NLL por janela em resultados/sgq-dev/nll/ e acrescenta uma linha a resultados/sgq-dev/sgq-teste.csv:
Q contra o bf16, Q do GPTQ-fp32 de referencia (4 e 3 bits, ja medidos na v3), diferenca pareada de NLL contra o GPTQ-fp32 de 3 bits
(bootstrap pareado, 10 000 reamostragens, semente 0) e reducao relativa de L = 1 - Q. A decisao de hiperparametros usa so este arquivo.
NAO roda em modelo de teste (Llama-3.2-3B, Qwen3-4B, SmolLM3-3B): trava abaixo.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
PY = RAIZ.parent / ".venv" / "bin" / "python"
DEV = ["meta-llama/Llama-3.2-3B", "Qwen/Qwen3-4B", "HuggingFaceTB/SmolLM3-3B"]
SAIDA = RAIZ / "resultados" / "sgq-teste"
NLL = RAIZ / "resultados" / "nll"
B = 10_000
CAMPOS = ["data", "commit", "modelo", "rotulo", "orcamento_bits", "amostras_sens", "bits_permitidos", "seed", "tamanho_gb",
          "ppl", "Q", "Q_ic_inf", "Q_ic_sup", "Q_gptq3", "Q_gptq4", "dNLL_vs_gptq3", "dNLL_ic_inf", "dNLL_ic_sup",
          "reducao_L_vs_gptq3", "frac_2b", "frac_3b", "frac_4b", "tempo_sens_s", "tempo_quant_s", "tempo_aval_s", "obs"]


def boot_q(fp, q, rng):
    """Q = exp(mean(nll_fp) - mean(nll_q)) com IC95% por bootstrap pareado sobre as janelas."""
    n = len(fp)
    idx = rng.integers(0, n, (B, n))
    qs = np.exp(fp[idx].mean(1) - q[idx].mean(1))
    return float(np.exp(fp.mean() - q.mean())), float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))


def boot_delta(a, b, rng):
    """media(a - b) (a = SGQ, b = referencia) com IC95%; negativo = SGQ melhor."""
    d = a - b
    n = len(d)
    m = d[rng.integers(0, n, (B, n))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--orcamento-bits", type=float, required=True)
    ap.add_argument("--amostras-sens", type=int, default=16, choices=[16])
    ap.add_argument("--bits-permitidos", default="2,3,4", choices=["2,3,4"])
    ap.add_argument("--seed", type=int, default=0, choices=[0])
    ap.add_argument("--rotulo", default="base")
    ap.add_argument("--obs", default="")
    a = ap.parse_args()
    if a.modelo not in DEV:
        sys.exit(f"{a.modelo} nao e modelo de teste ({DEV})")
    nome = a.modelo.split("/")[-1]
    ident = f"{nome}-sgq-{a.rotulo}-B{a.orcamento_bits:g}-n{a.amostras_sens}-b{a.bits_permitidos.replace(',', '')}-s{a.seed}"
    dest = RAIZ / "modelos" / "teste-sgq" / ident
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "nll").mkdir(exist_ok=True)
    if not (dest / "sgq.json").exists():
        subprocess.run([str(PY), str(RAIZ / "sgq.py"), "--model", a.modelo, "--mlx-path", str(dest), "--orcamento-bits",
                        str(a.orcamento_bits), "--bits-permitidos", a.bits_permitidos, "--amostras-sens", str(a.amostras_sens),
                        "--seed", str(a.seed), "--sens-cache",
                        str(SAIDA / "sens" / f"{nome}-n{a.amostras_sens}-b{a.bits_permitidos.replace(',', '')}-s{a.seed}.json")],
                       check=True)
    info = json.loads((dest / "sgq.json").read_text())

    sys.path.insert(0, str(RAIZ))
    import mlx.core as mx
    from avaliar import nll_por_janela
    from mlx_lm import load
    t0 = time.time()
    arq = SAIDA / "nll" / f"{ident}.npy"
    if not arq.exists():
        mx.set_cache_limit(int(1e9))
        modelo, tok = load(str(dest))
        nll, _ = nll_por_janela(modelo, tok, 2048)
        np.save(arq, nll)
    nll = np.load(arq)
    t_aval = time.time() - t0

    fp, g3, g4 = (np.load(NLL / f"{nome}-{m}.npy") for m in ("fp", "gptq_fp32-3b-g64-s0", "gptq_fp32-4b-g64-s0"))
    rng = np.random.default_rng(0)
    q, qlo, qhi = boot_q(fp, nll, rng)
    q3, q4 = (math.exp(fp.mean() - x.mean()) for x in (g3, g4))
    d, dlo, dhi = boot_delta(nll, g3, rng)
    red = ((1 - q3) - (1 - q)) / (1 - q3)
    tam = sum(f.stat().st_size for f in dest.glob("*.safetensors")) / 1e9
    fr = info["resumo"]["fracao_de_pesos_por_bits"]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    linha = dict(data=time.strftime("%Y-%m-%d"), commit=commit, modelo=a.modelo, rotulo=a.rotulo, orcamento_bits=a.orcamento_bits,
                 amostras_sens=a.amostras_sens, bits_permitidos=a.bits_permitidos, seed=a.seed, tamanho_gb=round(tam, 4),
                 ppl=round(math.exp(nll.mean()), 5), Q=round(q, 5), Q_ic_inf=round(qlo, 5), Q_ic_sup=round(qhi, 5),
                 Q_gptq3=round(q3, 5), Q_gptq4=round(q4, 5), dNLL_vs_gptq3=round(d, 5), dNLL_ic_inf=round(dlo, 5),
                 dNLL_ic_sup=round(dhi, 5), reducao_L_vs_gptq3=round(red, 4), frac_2b=round(fr.get("2", 0), 4),
                 frac_3b=round(fr.get("3", 0), 4), frac_4b=round(fr.get("4", 0), 4),
                 tempo_sens_s=round(info["tempo_sensibilidade_s"]), tempo_quant_s=round(info["tempo_quantizacao_s"]),
                 tempo_aval_s=round(t_aval), obs=a.obs)
    csv_ = SAIDA / "sgq-teste.csv"
    novo = not csv_.exists()
    with csv_.open("a", newline="") as f:
        w = csv.DictWriter(f, CAMPOS)
        if novo:
            w.writeheader()
        w.writerow(linha)
    print(json.dumps(linha, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
