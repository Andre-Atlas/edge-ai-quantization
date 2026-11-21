"""SGQ: quantizacao guiada por sensibilidade (protocolo-v4, etapa 8; adendo v4.1).

  python experimentos/sgq.py --model Qwen/Qwen3-0.6B --mlx-path DESTINO --orcamento-bits 3.0 [--bits-permitidos 2,3,4]
                             [--amostras-sens 16] [--group-size 64] [--seed 0] [--bits-lm-head 4] [--piso-gb 2.5]
  python experimentos/sgq.py --model Qwen/Qwen3-0.6B --mlx-path DESTINO --uniforme 4    # regressao: igual ao gptq_camada.py fp32

Tres passos:
 1) SENSIBILIDADE: para cada projecao linear dos blocos (q, k, v, o, gate, up, down) e cada numero de bits permitido, aumento
    de NLL (nats/token) nas amostras de calibracao (calibration_v5; nunca WikiText-2) quando SO essa projecao e quantizada por
    RTN (quantizar e desquantizar) e o resto fica em bf16. A passada recomeca no bloco da projecao (ativacoes do original em
    cache), o que custa em media metade de uma passada completa por medida.
 2) ALOCACAO: escolhe os bits de cada projecao minimizando a soma das sensibilidades sob um orcamento de tamanho (guloso por
    reducao de perda por byte sobre o fecho convexo de cada projecao; empate pela ordem do bloco). O custo em bytes inclui as
    escalas e vieses por grupo: bits + 32/grupo bits por peso.
 3) QUANTIZACAO: a mesma do gptq_camada.py --hessiana fp32 (compensacao de erro de GPTQ, Hessianas de uma camada por vez, ativacoes
    do modelo original), com os bits de cada projecao. A config grava os bits por modulo (formato de quantizacao por camada do
    mlx-lm). Com --uniforme N todas as projecoes recebem N bits: o resultado e o do gptq_camada.py fp32 (verificado em
    testes_v4.py num modelo pequeno e a verificar no Qwen3-0,6B).

Orcamento: --orcamento-bits X equivale ao tamanho das projecoes dos blocos com X bits nominais em todas (3.0 = B3, o tamanho do
GPTQ-fp32 de 3 bits; 3.5 = B35, o ponto medio entre 3 e 4 bits, pois o custo e linear nos bits). Embedding (6 bits, grupo 64)
e, se nao amarrado, lm_head (--bits-lm-head) ficam fora do orcamento e iguais nos metodos comparados.
Somente modelos densos sem janela deslizante (nn.Linear): MoE nao e suportado. Trava: aborta se memoria disponivel < --piso-gb.
"""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.quant.utils import load_data
from mlx_lm.utils import compute_bits_per_weight, load, save
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gptq_camada as G  # noqa: E402

GB = 1e9


# ---------------------------------------------------------------- partes puras (testadas sem modelo)
def bits_por_peso(bits, gs):
    """Bits por peso incluindo escala e vies (2 bytes cada) de cada grupo."""
    return bits + 32.0 / gs


def bytes_grupo(n_pesos, bits, gs):
    return n_pesos * bits_por_peso(bits, gs) / 8


def orcamento_bytes(n_pesos_total, bits_nominais, gs):
    return bytes_grupo(n_pesos_total, bits_nominais, gs)


def regularizar(perda):
    """Garante perda nao crescente com os bits: de mais para menos bits, o maximo acumulado (e >= 0). Ruido de medida pode
    dar sensibilidade menor a menos bits."""
    saida, acum = {}, 0.0
    for b in sorted(perda, reverse=True):
        acum = max(acum, max(perda[b], 0.0))
        saida[b] = acum
    return saida


def fecho(pontos):
    """Fecho convexo inferior de pontos (bytes, perda) ordenados por bytes crescente; so ficam as opcoes que podem ser
    otimas para algum preco por byte."""
    h = []
    for p in pontos:
        while len(h) >= 2:
            (x1, y1), (x2, y2) = h[-2], h[-1]
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):   # h[-1] nao fica abaixo da reta h[-2] -> p
                h.pop()
            else:
                break
        h.append(p)
    return h


def alocar(chaves, n_pesos, perda, bits_perm, gs, orcamento):
    """chaves: lista ordenada de projecoes; n_pesos[k]; perda[k] = {bits: delta NLL}; orcamento em bytes.
    Devolve {k: bits}. Determinista: empates pela ordem de `chaves`. Levanta ValueError se nem o minimo de bits cabe."""
    bits = sorted(bits_perm)
    aloc = {k: bits[0] for k in chaves}
    usado = sum(bytes_grupo(n_pesos[k], bits[0], gs) for k in chaves)
    if usado > orcamento + 1e-6:
        raise ValueError(f"orcamento {orcamento:.0f} B menor que o minimo ({usado:.0f} B com {bits[0]} bits)")
    passos = []
    for ordem, k in enumerate(chaves):
        reg = regularizar(perda[k])
        pts = [(bytes_grupo(n_pesos[k], b, gs), reg[b], b) for b in bits]
        h = fecho([(p[0], p[1]) for p in pts])
        por_x = {p[0]: p[2] for p in pts}
        for (x1, y1), (x2, y2) in zip(h, h[1:]):
            passos.append((-(y1 - y2) / (x2 - x1), ordem, k, por_x[x1], por_x[x2], x2 - x1))
    passos.sort(key=lambda s: (s[0], s[1], s[3]))                     # maior reducao de perda por byte primeiro
    for _, _, k, de, para, dbytes in passos:
        if aloc[k] == de and usado + dbytes <= orcamento + 1e-6:
            aloc[k] = para
            usado += dbytes
    return aloc


def resumo_alocacao(aloc, n_pesos, gs):
    total = sum(n_pesos.values())
    por_bits = {}
    for k, b in aloc.items():
        por_bits[b] = por_bits.get(b, 0) + n_pesos[k]
    nominal = sum(b * n_pesos[k] for k, b in aloc.items()) / total
    return {"bits_nominais_medios": nominal, "bits_por_peso_com_escalas": nominal + 32.0 / gs,
            "bytes": sum(bytes_grupo(n_pesos[k], b, gs) for k, b in aloc.items()),
            "fracao_de_pesos_por_bits": {b: v / total for b, v in sorted(por_bits.items())}}


# ---------------------------------------------------------------- modelo
def lineares(camada):
    folhas = tree_flatten(camada.leaf_modules(), is_leaf=nn.Module.is_module)
    out = [(k, m) for k, m in folhas if type(m) in G.TIPOS_GPTQ]
    assert all(type(m) is nn.Linear for _, m in out), "so modelos densos (nn.Linear); MoE nao suportado"
    return out


def _modulo(camada, chave):
    return functools.reduce(getattr, chave.split("."), camada)


def _definir(camada, chave, novo):
    *pais, nome = chave.split(".")
    setattr(functools.reduce(getattr, pais, camada), nome, novo)


def _nll_soma(model, h, tokens):
    interno = model.model
    h = interno.norm(h)
    logits = model.lm_head(h) if hasattr(model, "lm_head") else interno.embed_tokens.as_linear(h)
    logits = logits[:, :-1, :].astype(mx.float32)
    alvo = tokens[:, 1:]
    soma = (mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, alvo[..., None], axis=-1)[..., 0]).sum()
    mx.eval(soma)
    return soma.item(), alvo.size


def _nll_desde(model, i, acts, lotes):
    tot = n = 0
    for h, tok in zip(acts, lotes):
        for camada in model.model.layers[i:]:
            h = camada(h, create_attention_mask(h, None), None)
        s, m = _nll_soma(model, h, tok)
        tot, n = tot + s, n + m
    return tot / n


def medir_sensibilidade(model, lotes, bits_perm, gs):
    """Devolve ({"i:chave": {bits: delta NLL}}, {"i:chave": n_pesos}, nll_base)."""
    interno = model.model
    acts_in, h = [], [interno.embed_tokens(b) for b in lotes]
    for camada in interno.layers:
        mx.eval(h)
        acts_in.append(h)
        h = [camada(x, create_attention_mask(x, None), None) for x in h]
    base = _nll_desde(model, 0, acts_in[0], lotes)
    sens, n_pesos = {}, {}
    for i, camada in enumerate(tqdm(interno.layers, desc="Sensibilidade")):
        base_i = _nll_desde(model, i, acts_in[i], lotes)
        for chave, lin in lineares(camada):
            nome = f"{i}:{chave}"
            n_pesos[nome] = lin.weight.size
            w0, sens[nome] = lin.weight, {}
            for b in bits_perm:
                wq, s, bi = mx.quantize(w0, bits=b, group_size=gs)
                lin.weight = mx.dequantize(wq, s, bi, group_size=gs, bits=b)
                sens[nome][b] = _nll_desde(model, i, acts_in[i], lotes) - base_i
            lin.weight = w0
    return sens, n_pesos, base


def quantizar_sgq(model, lotes, aloc, gs, bits_lm_head, fallback_bits, fallback_group_size):
    """Copia de gptq_camada.quantizar_camada_a_camada (modo fp32) com bits por projecao: aloc["i:chave"] = bits."""
    interno = model.model
    erros = {}
    erro = lambda b: erros.setdefault(b, G.fazer_erro(b))                       # noqa: E731
    acts = [interno.embed_tokens(b) for b in lotes]
    mx.eval(acts)
    total_nan, bits_usados = 0, {}
    for idx, camada in enumerate(tqdm(interno.layers, desc="Camadas")):
        assert not getattr(camada, "use_sliding", False), "janela deslizante nao suportada"
        folhas = tree_flatten(camada.leaf_modules(), is_leaf=nn.Module.is_module)
        capt = [(k, G.Captura(m, "fp32")) for k, m in folhas if type(m) in G.TIPOS_GPTQ]
        camada.update_modules(tree_unflatten(capt))
        novas = []
        for h in acts:
            mask = create_attention_mask(h, None)
            novas.append(camada(h, mask, None))
            mx.eval(novas[-1], [c.H for _, c in capt])
        quant = []
        for k, c in capt:
            b = aloc[f"{idx}:{k}"]
            lin, n = G.quantizar_linear(c.modulo, c.H, b, gs, erro(b))
            total_nan += n
            if n:
                print(f"   !! camada {idx} {k}: Hinv com {n} NaN", flush=True)
            quant.append((k, lin))
            bits_usados[f"model.layers.{idx}.{k}"] = b
            c.H = None
        camada.update_modules(tree_unflatten(quant))
        acts = novas
        mx.clear_cache()
    if hasattr(model, "lm_head") and type(model.lm_head) in G.TIPOS_GPTQ:
        c = G.Captura(model.lm_head, "fp32")
        for h in acts:
            c(interno.norm(h))
            mx.eval(c.H)
        lin, n = G.quantizar_linear(c.modulo, c.H, bits_lm_head, gs, erro(bits_lm_head))
        total_nan += n
        model.lm_head = lin
        bits_usados["lm_head"] = bits_lm_head
    config = {"bits": bits_lm_head, "group_size": gs}
    for k, b in bits_usados.items():
        config[k] = {"bits": b, "group_size": gs}
    reserva = {"bits": fallback_bits, "group_size": fallback_group_size}
    q = []
    for k, l in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if hasattr(l, "to_quantized"):
            config[k] = reserva
            q.append((k, l.to_quantized(**reserva)))
    if q:
        model.update_modules(tree_unflatten(q))
    return model, config, total_nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", "-m", required=True)
    ap.add_argument("--mlx-path", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--orcamento-bits", type=float)
    g.add_argument("--uniforme", type=int)
    ap.add_argument("--bits-permitidos", default="2,3,4")
    ap.add_argument("--amostras-sens", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--bits-lm-head", type=int, default=4)
    ap.add_argument("--fallback-bits", type=int, default=6)
    ap.add_argument("--fallback-group-size", type=int, default=64)
    ap.add_argument("--sequence-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--piso-gb", type=float, default=2.5)
    ap.add_argument("--sens-cache", default=None, help="JSON da sensibilidade: lido se existir, gravado depois de medir")
    ap.add_argument("--saida-json", default=None, help="resumo (alocacao, sensibilidades, tempos); padrao: ao lado do modelo")
    a = ap.parse_args()
    G.vigiar(a.piso_gb)
    t0 = time.time()
    bits_perm = sorted(int(x) for x in a.bits_permitidos.split(","))

    mx.random.seed(a.seed)
    model, tok, config = load(a.model, lazy=True, return_config=True)
    dados = load_data(tok, -1, a.sequence_length)
    lotes = [dados[s : s + 8] for s in range(0, dados.shape[0], 8)]
    print(f"{a.model}: {dados.shape[0]} amostras, {len(lotes)} lotes", flush=True)

    t_sens = 0.0
    sens = base = None
    if a.uniforme is not None:
        aloc = {f"{i}:{k}": a.uniforme for i, c in enumerate(model.model.layers) for k, _ in lineares(c)}
        n_pesos = {f"{i}:{k}": m.weight.size for i, c in enumerate(model.model.layers) for k, m in lineares(c)}
    else:
        cache = Path(a.sens_cache) if a.sens_cache else None
        if cache and cache.exists():                  # mesma sensibilidade para B3 e B35 do mesmo modelo
            c = json.loads(cache.read_text())
            sens = {k: {int(b): v for b, v in d.items()} for k, d in c["sensibilidade"].items()}
            n_pesos, base, t_sens = c["n_pesos"], c["nll_base"], c["tempo_s"]
            print(f"[sgq] sensibilidade lida de {cache} (medida em {t_sens:.0f} s)", flush=True)
        else:
            ts = time.time()
            lotes_s = [dados[s : s + 2] for s in range(0, min(a.amostras_sens, dados.shape[0]), 2)]
            sens, n_pesos, base = medir_sensibilidade(model, lotes_s, bits_perm, a.group_size)
            t_sens = time.time() - ts
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"modelo": a.model, "amostras_sens": a.amostras_sens, "bits_permitidos": bits_perm,
                                             "seed": a.seed, "nll_base": base, "tempo_s": t_sens, "n_pesos": n_pesos,
                                             "sensibilidade": sens}))
        chaves = list(n_pesos)
        orc = orcamento_bytes(sum(n_pesos.values()), a.orcamento_bits, a.group_size)
        aloc = alocar(chaves, n_pesos, sens, bits_perm, a.group_size, orc)
    resumo = resumo_alocacao(aloc, n_pesos, a.group_size)
    print(f"[sgq] alocacao: {resumo}", flush=True)

    tq = time.time()
    model, config["quantization"], n_nan = quantizar_sgq(model, lotes, aloc, a.group_size, a.bits_lm_head,
                                                         a.fallback_bits, a.fallback_group_size)
    t_quant = time.time() - tq
    print(f"Quantized model with {compute_bits_per_weight(model):.3f} bits per weight.", flush=True)
    save(a.mlx_path, a.model, model, tok, config)
    saida = Path(a.saida_json) if a.saida_json else Path(a.mlx_path) / "sgq.json"
    saida.write_text(json.dumps({"modelo": a.model, "orcamento_bits": a.orcamento_bits, "uniforme": a.uniforme,
                                 "bits_permitidos": bits_perm, "amostras_sens": a.amostras_sens, "seed": a.seed,
                                 "nll_base_sens": base, "resumo": resumo, "alocacao": aloc, "sensibilidade": sens,
                                 "tempo_sensibilidade_s": t_sens, "tempo_quantizacao_s": t_quant,
                                 "tempo_total_s": time.time() - t0, "pico_mlx_gb": mx.get_peak_memory() / GB,
                                 "nan_em_hinv": n_nan}, indent=1))
    print(f"[sgq] sens {t_sens:.0f} s; quant {t_quant:.0f} s; total {time.time() - t0:.0f} s; "
          f"pico MLX {mx.get_peak_memory() / GB:.2f} GB; NaN em Hinv: {n_nan}", flush=True)


if __name__ == "__main__":
    main()
