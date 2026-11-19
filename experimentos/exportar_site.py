"""Gera site/data/resultados.json a partir de resultados.csv, K-quants e hipóteses (v2 e v3).

Tolerante a colunas novas ou ausentes: colunas desconhecidas são preservadas
(números viram float, vazio vira null). Uso:
    .venv/bin/python experimentos/exportar_site.py
"""
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "experimentos" / "resultados" / "resultados.csv"
PILOTO = RAIZ / "experimentos" / "resultados" / "piloto-v0.csv"  # usado enquanto a matriz nao gerou resultados.csv
KQUANT = RAIZ / "experimentos" / "resultados" / "kquant.csv"
KQUANT_VEL = RAIZ / "experimentos" / "resultados" / "kquant-velocidade.csv"
HIPOTESES = RAIZ / "experimentos" / "resultados" / "hipoteses.json"
HIPOTESES_V3 = RAIZ / "experimentos" / "resultados" / "hipoteses-v3.json"
H3_NLL = RAIZ / "experimentos" / "resultados" / "h3_nll.json"
SAIDA = RAIZ / "site" / "data" / "resultados.json"

TEXTO = {"data", "modelo", "metodo", "mlx_lm", "mlx", "python", "commit", "git_commit", "status", "fonte", "ferramenta", "tipo", "llamacpp_versao"}


def valor(coluna, bruto):
    """Converte uma célula do CSV para número ou string limpa, preservando vazios/NaN como None."""
    bruto = (bruto or "").strip()
    if bruto == "":
        return None
    if coluna in TEXTO:
        return bruto
    try:
        v = float(bruto)
    except ValueError:
        return bruto
    if math.isnan(v) or math.isinf(v):
        return None
    return int(v) if v.is_integer() and coluna in {"bits", "grupo", "seq", "tokens_avaliados", "seed"} else v


def _float_seguro(val: object) -> float | None:
    """Converte valor para float finito; retorna None para vazio, erro, NaN ou Inf."""
    if val is None:
        return None
    if isinstance(val, str):
        val = val.strip()
        if val == "":
            return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _ler_json_opcional(caminho: Path) -> dict | list | None:
    """Carrega um arquivo JSON se existir e for válido; caso contrário retorna None."""
    if not caminho.exists():
        return None
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"aviso: {caminho.name} inválido ({e}); ignorado")
        return None


def _calcular_razoes(linhas: list[dict]) -> None:
    """Calcula razao_ppl, perda_pct e q_acc relativos à linha fp mais recente de cada modelo."""
    ref_ppl = {}
    ref_acc = {}
    for linha in linhas:
        if linha.get("metodo") == "fp":
            if linha.get("ppl_wikitext2") is not None:
                ref_ppl[linha.get("modelo")] = linha["ppl_wikitext2"]
            if linha.get("acc_media") is not None:
                ref_acc[linha.get("modelo")] = linha["acc_media"]
    for linha in linhas:
        fp, q = ref_ppl.get(linha.get("modelo")), linha.get("ppl_wikitext2")
        linha["razao_ppl"] = round(fp / q, 6) if (fp is not None and fp > 0 and q is not None and q > 0) else None
        linha["perda_pct"] = round((1 - linha["razao_ppl"]) * 100, 4) if linha["razao_ppl"] is not None else None
        fp_acc, q_acc = ref_acc.get(linha.get("modelo")), linha.get("acc_media")
        linha["q_acc"] = (
            round(q_acc / fp_acc, 6)
            if (fp_acc is not None and fp_acc > 0 and q_acc is not None)
            else None
        )


def _linhas_kquant(
    kq_rows: list[dict],
    kv_rows: list[dict] | None,
    fonte: str,
    incluir_f16: bool = False,
) -> list[dict]:
    """Constrói as entradas K-quant normalizadas pelo F16 do llama.cpp com velocidade opcional."""
    f16 = {}
    for row in kq_rows:
        if row.get("tipo") == "F16":
            ppl_f16 = _float_seguro(row.get("ppl"))
            if ppl_f16 is not None and ppl_f16 > 0:
                f16[row.get("modelo")] = ppl_f16

    vel_map = {
        (str(vel.get("modelo") or "").split("/")[-1], vel.get("tipo")): vel
        for vel in (kv_rows or [])
    }
    linhas = []
    for row in kq_rows:
        modelo = row.get("modelo")
        tipo = row.get("tipo")
        if (not incluir_f16 and tipo == "F16") or modelo not in f16:
            continue
        ppl = _float_seguro(row.get("ppl"))
        razao = 1.0 if tipo == "F16" else (round(f16[modelo] / ppl, 6) if (ppl is not None and ppl > 0) else None)
        curto = str(modelo or "").split("/")[-1]
        vel = vel_map.get((curto, tipo), {})
        versao_lcpp = str(row.get("llamacpp_versao") or "").strip()
        bits_nom = _float_seguro(row.get("bits_nominais"))
        linhas.append({
            "modelo": modelo,
            "metodo": "kquant",
            "tipo": tipo,
            "bits": int(bits_nom) if bits_nom is not None else None,
            "bits_por_peso": _float_seguro(row.get("bits_por_peso")),
            "tamanho_gb": _float_seguro(row.get("tamanho_gb")),
            "ppl_wikitext2": None,
            "ppl_llamacpp": ppl,
            "kld_media": _float_seguro(row.get("kld_media")),
            "top1_igual": _float_seguro(row.get("top1_igual")),
            "razao_ppl": razao,
            "perda_pct": round((1 - razao) * 100, 4) if razao is not None else None,
            "q_acc": None,
            "prefill_tps": _float_seguro(vel.get("prefill_tps")),
            "prefill_tps_dp": _float_seguro(vel.get("prefill_tps_dp")),
            "decode_tps": _float_seguro(vel.get("decode_tps")),
            "decode_tps_dp": _float_seguro(vel.get("decode_tps_dp")),
            "data": row.get("data"),
            "fonte": fonte,
            "ferramenta": f"llama.cpp {versao_lcpp}".strip(),
        })
    return linhas


def main():
    origem = CSV if CSV.exists() else PILOTO
    with origem.open(newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        colunas = list(leitor.fieldnames or [])
        todas_linhas = [{c: valor(c, r.get(c)) for c in colunas} for r in leitor]
    fonte = "matriz" if origem == CSV else "piloto"
    for linha in todas_linhas:
        linha["fonte"], linha["ferramenta"] = fonte, "mlx-lm"

    linhas_invalidas = [
        linha for linha in todas_linhas
        if str(linha.get("status") or "").startswith("falhou")
    ]
    # fora dos graficos: falhas e quantizacoes ainda sem avaliacao (status "quantizado", sem PPL)
    linhas = [
        linha for linha in todas_linhas
        if not str(linha.get("status") or "").startswith("falhou")
        and str(linha.get("status") or "") != "quantizado"
    ]
    _calcular_razoes(linhas)

    # K-quants (llama.cpp): a PPL absoluta usa outro janelamento e NAO e comparavel a do MLX;
    # so a razao contra o F16 do proprio llama.cpp entra nos graficos.
    kquants_completos = []
    if KQUANT.exists():
        kq = list(csv.DictReader(KQUANT.open(newline="", encoding="utf-8")))
        kv = list(csv.DictReader(KQUANT_VEL.open(newline="", encoding="utf-8"))) if KQUANT_VEL.exists() else []
        linhas.extend(_linhas_kquant(kq, kv, fonte, incluir_f16=False))
        kquants_completos = _linhas_kquant(kq, kv, fonte, incluir_f16=True)

    hip = _ler_json_opcional(HIPOTESES)
    hip_v3 = _ler_json_opcional(HIPOTESES_V3)
    h3_nll = _ler_json_opcional(H3_NLL)

    saida = {
        "gerado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fonte": fonte,
        "colunas": colunas + ["razao_ppl", "perda_pct", "q_acc", "fonte", "ferramenta"],
        "n_linhas": len(linhas),
        "modelos": sorted({l["modelo"] for l in linhas if l.get("modelo")}),
        "linhas": linhas,
        "linhas_invalidas": linhas_invalidas,
        "kquants_completos": kquants_completos,
        "hipoteses": hip,
        "hipoteses_v3": hip_v3,
        "h3_nll": h3_nll,
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(saida, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(f"{len(linhas)} linhas -> {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
