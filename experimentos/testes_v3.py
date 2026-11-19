"""Testes sinteticos das regras da v3 (analise_v3.py) e do empacotamento de 3 bits (gptq_camada.empacotar). Sem modelos: ~10 s.

  python experimentos/testes_v3.py
Os dados de NLL sao gerados aqui (nada e lido de resultados/); cada caso fixa o veredito esperado pela secao 3 do
protocolo-v3, inclusive os ramos de N insuficiente e de IC que cruza o limiar.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analise as A2  # noqa: E402
import analise_v3 as A  # noqa: E402

falhas = []


def checar(nome: str, ok: bool, detalhe: str = "") -> None:
    print(("PASSOU " if ok else "FALHOU ") + nome + (": " + detalhe if detalhe else ""), flush=True)
    if not ok:
        falhas.append(nome)


# ---------- regras puras ----------
checar("ampliar sem sigma nao muda", A.ampliar((0.9, 1.0), 0) == (0.9, 1.0))
lo, hi = A.ampliar((0.94, 0.96), 0.01)
checar("ampliar mantem centro e alarga", abs((lo + hi) / 2 - 0.95) < 1e-12 and hi - lo > 0.02, f"{lo:.4f}-{hi:.4f}")
checar("H1 sucesso", A.classificar_h1((0.90, 0.92), [(0.951, 0.96), (0.80, 0.85)]) == "sucesso")
checar("H1 contrario por RTN >= 0,95", A.classificar_h1((0.951, 0.97), [(0.96, 0.98)]) == "contrario")
checar("H1 contrario por nenhum ciente", A.classificar_h1((0.80, 0.82), [(0.90, 0.949), (0.93, 0.94)]) == "contrario")
checar("H1 indeterminado (IC cruza 0,95)", A.classificar_h1((0.80, 0.82), [(0.945, 0.955)]) == "indeterminado")
checar("lado: sim/contrario/indet", [A.classificar_lado(i) for i in [(0.1, 0.2), (-0.2, -0.1), (-0.1, 0.1)]]
       == ["sim", "contrario", "indeterminado"])
checar("lado invertido (razao < 0,8)", A.classificar_lado((0.5, 0.7), 0.8, maior_e_bom=False) == "sim"
       and A.classificar_lado((0.85, 0.9), 0.8, maior_e_bom=False) == "contrario")
checar("proporcao corrobora 8/9", A.veredito_proporcao(8, 0, 9) == "corroborada")
checar("proporcao 7/9 nao corrobora (77,8% < 80%)", A.veredito_proporcao(7, 1, 9) == "inconclusiva")
checar("proporcao refuta 6/9 contrarios", A.veredito_proporcao(2, 6, 9) == "refutada")
checar("proporcao N<5", A.veredito_proporcao(4, 0, 4).startswith("nao avaliavel"))
checar("H2 limiares", [A.veredito_h2(k, 8) for k in (6, 5, 3)] == ["corroborada", "inconclusiva", "refutada"]
       and A.veredito_h2(5, 5).startswith("nao avaliavel"))
checar("H3 combina metades", A.veredito_h3("corroborada", "corroborada") == "corroborada"
       and A.veredito_h3("corroborada", "refutada") == "refutada" and A.veredito_h3("corroborada", "inconclusiva") == "inconclusiva")


# ---------- ponta a ponta com NLL sintetica ----------
rng = np.random.default_rng(1)
NJ = 140


def janelas(base, ruido=0.02):
    return base + rng.normal(0, ruido, NJ)


def tab_sintetica(perda4_rtn, perda4_ciente, perda3_rtn, perda3_ciente, perda2_rtn, modelos):
    """perdas em nats/token (D_b); Q = exp(-D). Mesmos valores em todos os modelos, salvo o acrescimo por tamanho."""
    t = {}
    pos = {m: i for fam in A.FAMILIAS.values() for i, m in enumerate(fam)}
    for m in modelos:
        f = janelas(3.0)
        t[(m, "fp", 16, "0")] = f
        esc = 1 - 0.15 * pos.get(m, 0)                 # na familia, o menor perde mais (ordem da H2 verdadeira)
        t[(m, "rtn", 4, "0")] = f + perda4_rtn * esc + rng.normal(0, 0.002, NJ)
        t[(m, "rtn", 3, "0")] = f + perda3_rtn * esc + rng.normal(0, 0.002, NJ)
        t[(m, "rtn", 2, "0")] = f + perda2_rtn * esc + rng.normal(0, 0.002, NJ)
        for met in ("awq", "gptq_fp32"):
            t[(m, met, 4, "0")] = f + perda4_ciente * esc + rng.normal(0, 0.002, NJ)
            t[(m, met, 3, "0")] = f + perda3_ciente * esc + rng.normal(0, 0.002, NJ)
    return t


# cenario 1: H1 verdadeira (RTN perde ~10%, ciente ~2%), H3 verdadeira (superlinear; ciente reduz L a 3 bits), H2 verdadeira
t1 = tab_sintetica(0.11, 0.02, 0.4, 0.15, 2.0, A.MODELOS)
v, _, det = A.h1(t1, 0.0, A.MODELOS)
checar("ponta a ponta H1 corroborada", v == "corroborada", det)
v, _, det = A.h2(t1, 0.0)
checar("ponta a ponta H2 corroborada", v == "corroborada", det)
v, _, det = A.h3(t1, 0.0, A.MODELOS)
checar("ponta a ponta H3 corroborada", v == "corroborada", det)

# cenario 2: RTN ja retem >= 95% (perda 1%) -> H1 refutada; incrementos lineares (0,1 / 0,2 / 0,3) -> H3 refutada
t2 = tab_sintetica(0.01, 0.005, 0.2, 0.19, 0.3, A.MODELOS)
v, _, det = A.h1(t2, 0.0, A.MODELOS)
checar("ponta a ponta H1 refutada", v == "refutada", det)
v, _, det = A.h3(t2, 0.0, A.MODELOS)
checar("ponta a ponta H3 refutada", v == "refutada", det)

# cenario 3: so os 4 novos -> N < 5 em H1 (sem veredito); sigma_cal grande deixa a H1 indeterminada
v, _, det = A.h1(t1, 0.0, A.NOVOS)
checar("so novos: N insuficiente", v.startswith("nao avaliavel"), det)
v, _, det = A.h1(tab_sintetica(0.11, 0.045, 0.4, 0.15, 2.0, A.MODELOS), 0.05, A.MODELOS)
checar("sigma_cal grande -> nao corrobora", v != "corroborada", det)

# empacotamento de 3 bits = formato do mx.quantize
import mlx.core as mx  # noqa: E402
from gptq_camada import empacotar  # noqa: E402
from mlx_lm.quant.gptq import quantize as q_mlxlm  # noqa: E402

mx.random.seed(2)
# (a) FORMATO, exato: inteiros com 0 e n_bins em todo grupo (escala 1, vies 0 sem arredondamento) -> mesmos bits do mx.quantize
ok = True
for forma in [(64, 128), (300, 2560)]:
    for bits in (2, 3, 4, 6, 8):
        n = 2**bits - 1
        qi = np.random.default_rng(bits).integers(0, n + 1, forma)
        qi[:, ::64], qi[:, 1::64] = 0, n
        w = mx.array(qi.astype(np.float32))
        wq, s, b = mx.quantize(w, bits=bits, group_size=64)
        ok &= bool(mx.array_equal(empacotar(w, bits, s, b), wq))
checar("empacotar: formato identico ao mx.quantize (2,3,4,6,8 bits)", ok)
# (b) valores reais: identico ao quantize do mlx-lm (2,4,8) e ao mx.quantize salvo empates de arredondamento (<0,01% das palavras)
ok, pior = True, 0.0
for forma in [(64, 128), (300, 2560)]:
    w = mx.random.normal(forma)
    for bits in (2, 3, 4, 6, 8):
        wq, s, b = mx.quantize(w, bits=bits, group_size=64)
        p = empacotar(w, bits, s, b)
        if bits in (2, 4, 8):
            ok &= bool(mx.array_equal(p, q_mlxlm(w, bits, s, b)))
        pior = max(pior, float((np.array(p) != np.array(wq)).mean()))
checar("empacotar: igual ao mlx-lm (2,4,8) e empates < 0,01% (3,6)", ok and pior < 1e-4, f"pior fracao diferente {pior:.6f}")

# ---------- Etapa 5: concordancia Q x Q_acc e variancia das replicas AWQ (analise.py) ----------
linhas_sint = [
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "fp", "bits": 16, "seed": "0", "ppl_wikitext2": "20.0", "acc_media": "0.50", "Q": 1.0, "Q_acc": 1.0, "ic": (1.0, 1.0)},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "rtn", "bits": 4, "seed": "0", "ppl_wikitext2": "22.0", "acc_media": "0.46", "Q": 20.0 / 22.0, "Q_acc": 0.46 / 0.50, "ic": (0.90, 0.92)},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "awq", "bits": 4, "seed": "0", "ppl_wikitext2": "21.0", "acc_media": "0.49", "Q": 20.0 / 21.0, "Q_acc": 0.49 / 0.50, "ic": (0.94, 0.96)},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "awq", "bits": 4, "seed": "1", "ppl_wikitext2": "20.8", "acc_media": "0.492", "Q": 20.0 / 20.8, "Q_acc": 0.492 / 0.50, "ic": (0.95, 0.97)},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "awq", "bits": 4, "seed": "2", "ppl_wikitext2": "21.2", "acc_media": "0.488", "Q": 20.0 / 21.2, "Q_acc": 0.488 / 0.50, "ic": (0.93, 0.95)},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "dwq", "bits": 4, "seed": "0", "ppl_wikitext2": "20.5", "acc_media": "0.495", "Q": 20.0 / 20.5, "Q_acc": 0.495 / 0.50, "ic": (0.96, 0.98)},
]
conc = A2.concordancia_acuracia(linhas_sint, modelos=["Qwen/Qwen3-0.6B"])
checar("concordancia Q x Q_acc: correlacao positiva e melhor ciente coincide",
       conc["n_pares"] == 3 and conc["pearson_r"] > 0.95 and conc["spearman_rho"] > 0.95
       and conc["por_modelo_4b"]["Qwen/Qwen3-0.6B"]["melhor_ciente_coincide"] is True,
       str(conc))
rep = A2.variancia_replicas_awq(linhas_sint, modelos=["Qwen/Qwen3-0.6B"])
checar("replicas AWQ: sigma_cal e CV calculados para 3 sementes",
       "Qwen/Qwen3-0.6B" in rep["por_modelo"] and 0 < rep["sigma_cal_combinado"] < 0.02
       and 0 < rep["por_modelo"]["Qwen/Qwen3-0.6B"]["cv_ppl_pct"] < 2.0,
       str(rep))

# casos de borda numericos: empates em _ranks, variancia nula, divergencia de melhor ciente e artefatos do artigo
checar("_ranks trata empates simples, multiplos e vetor vazio",
       np.allclose(A2._ranks([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])
       and np.allclose(A2._ranks([5, 5, 5]), [2.0, 2.0, 2.0])
       and len(A2._ranks([])) == 0)
linhas_const = [
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "rtn", "bits": 4, "seed": "0", "Q": 0.90, "Q_acc": 0.95},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "awq", "bits": 4, "seed": "0", "Q": 0.90, "Q_acc": 0.96},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "dwq", "bits": 4, "seed": "0", "Q": 0.92, "Q_acc": 0.94},
]
conc_div = A2.concordancia_acuracia(linhas_const, modelos=["Qwen/Qwen3-0.6B"])
checar("concordancia Q x Q_acc: detecta divergencia entre melhor ciente Q (dwq) e Q_acc (awq)",
       conc_div["por_modelo_4b"]["Qwen/Qwen3-0.6B"]["melhor_ciente_coincide"] is False)
conc_var0 = A2.concordancia_acuracia(linhas_const[:2], modelos=["Qwen/Qwen3-0.6B"])
checar("concordancia Q x Q_acc: variancia nula retorna None sem NaN",
       conc_var0["pearson_r"] is None and conc_var0["spearman_rho"] is None)

import gerar_tabelas_artigo as GTA  # noqa: E402
checar("gerar_tabelas_artigo: _safe_div protege divisao por zero",
       GTA._safe_div(10.0, 0.0, -1.0) == -1.0 and GTA._safe_div(10.0, 2.0) == 5.0
       and (GTA.TABS / "tabela2_qualidade_mlx.md").exists()
       and (GTA.FIGS / "figura1_pareto_qualidade_tamanho.svg").exists())

import exportar_site as ES  # noqa: E402
linhas_es = [
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "fp", "bits": 16, "ppl_wikitext2": 20.0, "acc_media": 0.50},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "gptq_fp32", "bits": 4, "ppl_wikitext2": 22.0, "acc_media": 0.48},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "rtn", "bits": 4, "ppl_wikitext2": 25.0, "acc_media": None},
    {"modelo": "Qwen/Qwen3-0.6B", "metodo": "rtn", "bits": 2, "ppl_wikitext2": 500.0, "acc_media": 0.0},
]
ES._calcular_razoes(linhas_es)
kq_es = [
    {"modelo": "Qwen/Qwen3-0.6B", "tipo": "F16", "bits_nominais": "16", "bits_por_peso": "16.07",
     "tamanho_gb": "1.509", "ppl": "18.39", "kld_media": "0.0", "llamacpp_versao": "v0.7.0", "data": "2026-10-22"},
    {"modelo": "Qwen/Qwen3-0.6B", "tipo": "Q4_K_M", "bits_nominais": "4", "bits_por_peso": "5.15",
     "tamanho_gb": "0.484", "ppl": "19.59", "kld_media": "0.0672", "llamacpp_versao": "v0.7.0", "data": "2026-10-22"},
    {"modelo": "Qwen/Qwen3-0.6B", "tipo": "Q2_K", "bits_nominais": "2", "bits_por_peso": "3.70",
     "tamanho_gb": "0.347", "ppl": "nan", "kld_media": "0.84", "llamacpp_versao": "v0.7.0", "data": "2026-10-22"},
]
kv_es = [
    {"modelo": "Qwen3-0.6B", "tipo": "Q4_K_M", "prefill_tps": "13314.6", "prefill_tps_dp": "19.1",
     "decode_tps": "274.2", "decode_tps_dp": "10.9"},
]
kq_linhas_es = ES._linhas_kquant(kq_es, kv_es, "matriz")
kq_linhas_f16 = ES._linhas_kquant(kq_es, kv_es, "matriz", incluir_f16=True)
checar("exportar_site: q_acc (incluindo 0.0), sanitizacao NaN, JSON opcional e kquant-velocidade",
       linhas_es[1]["q_acc"] == 0.96
       and linhas_es[2]["q_acc"] is None
       and linhas_es[3]["q_acc"] == 0.0
       and len(kq_linhas_es) == 2
       and len(kq_linhas_f16) == 3
       and kq_linhas_f16[0]["razao_ppl"] == 1.0
       and kq_linhas_es[0]["decode_tps"] == 274.2
       and kq_linhas_es[0]["prefill_tps"] == 13314.6
       and kq_linhas_es[0]["razao_ppl"] == round(18.39 / 19.59, 6)
       and kq_linhas_es[1]["ppl_llamacpp"] is None
       and kq_linhas_es[1]["decode_tps"] is None
       and ES._ler_json_opcional(Path("/caminho/inexistente.json")) is None)

print(f"\n{len(falhas)} falha(s)" + (f": {falhas}" if falhas else ""))
sys.exit(1 if falhas else 0)
