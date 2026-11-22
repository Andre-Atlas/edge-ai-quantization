"""Veredito de H5 e H6 do SGQ a partir de resultados/sgq-teste (protocolo-v4, secao 2.4; v4.2).

  python experimentos/analise_sgq_teste.py
H5 (B3): sim = IC95% de dNLL < 0 e reducao de L >= 20%; contrario = IC95% de dNLL >= 0 (limite inferior >= 0); senao indeterminado.
Corroborada se 3/3 sim; refutada se >= 2 contrarios; senao inconclusiva. B35 so reportado.
H6: tempo SGQ (sensibilidade + quantizacao) <= 1,5 x tempo GPTQ-fp32 remedido (resultados/sgq-teste/gptq-tempo.csv).
"""
import csv
from pathlib import Path

R = Path(__file__).resolve().parent / "resultados" / "sgq-teste"
linhas = list(csv.DictReader(open(R / "sgq-teste.csv")))
tg = {l["modelo"]: float(l["tempo_s"]) for l in csv.DictReader(open(R / "gptq-tempo.csv"))} if (R / "gptq-tempo.csv").exists() else {}
sim = contra = 0
h6ok = h6mau = 0
saida = ["# Veredito do teste congelado do SGQ (H5, H6)", ""]
for l in linhas:
    d_inf, d_sup = float(l["dNLL_ic_inf"]), float(l["dNLL_ic_sup"])
    red = float(l["reducao_L_vs_gptq3"])
    cls = "sim" if d_sup < 0 and red >= 0.20 else ("contrário" if d_inf >= 0 else "indeterminado")
    t = float(l["tempo_sens_s"]) + float(l["tempo_quant_s"])
    g = tg.get(l["modelo"])
    razao = f"{t / g:.2f}x" if g else "n/d"
    saida.append(f"- {l['modelo']} B{l['orcamento_bits']}: Q={l['Q']} (IC {l['Q_ic_inf']}–{l['Q_ic_sup']}), GPTQ-fp32 Q={l['Q_gptq3']}, "
                 f"dNLL={l['dNLL_vs_gptq3']} (IC {d_inf}–{d_sup}), redução de L={red:.1%}, tempo SGQ {t:.0f}s ({razao} do GPTQ-fp32) → "
                 f"{cls if float(l['orcamento_bits']) == 3.0 else 'secundário'}")
    if float(l["orcamento_bits"]) == 3.0:
        sim += cls == "sim"
        contra += cls == "contrário"
        if g:
            h6ok += t <= 1.5 * g
            h6mau += t > 1.5 * g
h5 = "corroborada" if sim == 3 else "refutada" if contra >= 2 else "inconclusiva"
h6 = "n/d (sem tempo de referência)" if not tg else "corroborada" if h6ok == 3 else "refutada" if h6mau >= 2 else "inconclusiva"
saida += ["", f"**H5: {h5}** ({sim} sim, {contra} contrário, de 3).", f"**H6: {h6}** ({h6ok} dentro de 1,5x, {h6mau} acima). Pico de memória não comparado aqui."]
(R / "veredito.md").write_text("\n".join(saida) + "\n")
print("\n".join(saida))
