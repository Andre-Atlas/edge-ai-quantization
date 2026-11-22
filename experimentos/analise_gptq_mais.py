"""Analise do GPTQ+ (protocolo-v4.3): escolha no desenvolvimento, H8 nos modelos de teste e portao do 72B.

  python experimentos/analise_gptq_mais.py [--config ESCOLHIDA]
Le resultados/gptq-mais/gptq-mais.csv (ultima linha por modelo e configuracao) e grava resultados/gptq-mais/veredito.md.
"""
import argparse
import csv
from pathlib import Path

R = Path(__file__).resolve().parent / "resultados" / "gptq-mais"
ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
a = ap.parse_args()
ult = {}
for l in csv.DictReader(open(R / "gptq-mais.csv")):
    ult[(l["modelo"], l["config"])] = l
f = lambda l, k: float(l[k])
out = ["# GPTQ+ (v4.3)", "", "| papel | modelo | config | Q (IC95%) | Q base | dNLL vs base (IC95%) | t quant (s) |", "|---|---|---|---|---|---|---|"]
for (m, c), l in sorted(ult.items(), key=lambda x: (x[1]["papel"], x[0])):
    out.append(f"| {l['papel']} | {m} | {c} | {l['Q']} ({l['Q_ic_inf']}–{l['Q_ic_sup']}) | {l['Q_base']} | "
               f"{l['dNLL_vs_base']} ({l['dNLL_ic_inf']}–{l['dNLL_ic_sup']}) | {l['tempo_quant_s']} |")
# escolha (secao 2)
dev = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]
ordem = ["seq", "act", "seqact"]
cand = {c: [ult.get((m, c)) for m in dev] for c in ordem}
cand = {c: v for c, v in cand.items() if all(v)}
escolha = None
if cand:
    media = {c: sum(f(l, "dNLL_vs_base") for l in v) / 2 for c, v in cand.items()}
    venc = min(media, key=media.get)
    for c in ordem[: ordem.index(venc)]:                  # mais simples com IC sobreposto nos dois modelos fica
        if c in cand and all(f(cand[c][i], "dNLL_ic_inf") <= f(cand[venc][i], "dNLL_ic_sup") for i in range(2)):
            venc = c
            break
    escolha = venc if all(f(l, "dNLL_ic_sup") < 0 for l in cand[venc]) else "base"
    out += ["", "## Escolha (desenvolvimento)", "", "ΔNLL médio contra a base: " +
            ", ".join(f"{c} {v:+.5f}" for c, v in media.items()), f"**Configuração escolhida: {escolha}**"]
c = a.config or escolha
if c and c != "base":
    teste = ["meta-llama/Llama-3.2-3B", "Qwen/Qwen3-4B", "HuggingFaceTB/SmolLM3-3B"]
    cls = []
    for m in teste:
        l = ult.get((m, c))
        if l:
            cls.append("sim" if f(l, "dNLL_ic_sup") < 0 else "contrário" if f(l, "dNLL_ic_inf") >= 0 else "indeterminado")
    if len(cls) == 3:
        h8 = "corroborada" if cls.count("sim") == 3 else "refutada" if cls.count("contrário") >= 2 else "inconclusiva"
        q3 = ult.get(("Qwen/Qwen2.5-3B", c))
        fam = q3 is not None and f(q3, "dNLL_ic_sup") < 0
        portao = cls.count("sim") >= 2 and fam
        out += ["", "## H8 (teste)", "", f"Classes: {dict(zip(teste, cls))}", f"**H8: {h8}**",
                f"Qwen2.5-3B com ΔNLL < 0 (IC95%): {fam}",
                f"**Portão do 72B: {'GPTQ+ (' + c + ')' if portao else 'GPTQ-fp32 base'}**"]
(R / "veredito.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
