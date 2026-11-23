"""GPTQ camada a camada: a mesma quantizacao do mlx-lm 0.32.2 (mlx_lm.quant.gptq) com pico de memoria muito menor.

  python experimentos/gptq_camada.py --model Qwen/Qwen3-0.6B --mlx-path DESTINO [--bits 4] [--group-size 64] [--seed 0]
                                     [--hessiana bf16|fp32] [--piso-gb 2.5]

O gptq.py do mlx-lm instala um acumulador de Hessiana em TODAS as camadas lineares, roda o modelo e so depois quantiza
(Hessianas de todas as camadas vivas ao mesmo tempo: ~1,5 x seu tamanho, 14,7 GB no Qwen3-1,7B). Aqui o modelo e percorrido
camada a camada: coleta-se a Hessiana de uma camada, quantiza-se, solta-se, e as ATIVACOES PASSADAS A PROXIMA CAMADA SAO AS
DO MODELO ORIGINAL (nao as do quantizado), exatamente como no mlx-lm, onde todas as Hessianas vem de uma unica passada no
modelo original. Matematica identica; o laco de quantizacao (inversa da Hessiana, erro, atualizacao dos pesos, escalas por
grupo) e copiado do mlx-lm sem alteracoes. A semente, os dados de calibracao (calibration_v5, todas as amostras, 512 tokens),
o lote de 8 e as camadas de reserva (embedding a 6 bits, grupo 64) tambem sao os mesmos.

--hessiana bf16 (padrao): reproduz o Catcher do mlx-lm (produto x^T x em bf16, somado em float32) -> VALIDACAO contra o padrao.
--hessiana fp32: calcula o produto em float32 -> desvio A do protocolo-v2; evita o NaN do SmolLM3. Na v3 e o metodo
"GPTQ corrigido" (protocolo-v3, secao 2).
--bits 3 (v3): o empacotamento do mlx-lm so aceita 2, 4 e 8 bits; para 3 bits usa-se empacotar() (fluxo de bits contiguo,
identico ao formato do mx.quantize: conferido bit a bit em matrizes aleatorias). 2, 4 e 8 bits continuam no do mlx-lm.
Apenas modelos sem janela deslizante (os cinco do estudo). Trava de seguranca: aborta se a memoria disponivel < --piso-gb.
"""
import argparse
import os
import tempfile
import threading
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import psutil
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.quant.gptq import quantize  # empacotamento de bits do mlx-lm
from mlx_lm.quant.utils import load_data
from mlx_lm.utils import compute_bits_per_weight, load, save
from tqdm import tqdm

GB = 1e9
TIPOS_GPTQ = {nn.Linear, SwitchLinear}


class Captura(nn.Module):
    """Equivale ao Catcher do mlx-lm: acumula H = soma de x^T x nas entradas do modulo linear."""

    def __init__(self, modulo, modo, acumula=True):
        super().__init__()
        self.modulo = modulo
        self.modo = modo
        self.acumula = acumula                            # False: outro modulo com a MESMA entrada ja acumula (v4.3)
        self.H = mx.array(0.0)

    def __call__(self, x, *args, **kwargs):
        if self.acumula:
            xf = x.flatten(0, -2)
            if self.modo == "fp32":
                xf = xf.astype(mx.float32)
            self.H = self.H + xf.T @ xf
        return self.modulo(x, *args, **kwargs)


# modulos que recebem exatamente a mesma entrada no bloco (mesmo x): a Hessiana e identica e e calculada uma vez (v4.3).
# Vale para Qwen2/Qwen3/Llama/SmolLM3 (q/k/v leem a saida da input_layernorm; gate/up a da post_attention_layernorm).
MESMA_ENTRADA = {"self_attn.q_proj": "attn", "self_attn.k_proj": "attn", "self_attn.v_proj": "attn",
                 "mlp.gate_proj": "mlp", "mlp.up_proj": "mlp"}


def empacotar(w, bits, scales, biases):
    """Mesmos inteiros do quantize do mlx-lm, empacotados como no mx.quantize: o elemento i ocupa os bits [i*bits, (i+1)*bits)
    de um fluxo contiguo de palavras uint32 (vale para 3 e 6 bits, que nao dividem 32)."""
    n_bins = 2**bits - 1
    w = mx.unflatten(w, -1, (scales.shape[-1], -1))
    q = mx.clip(mx.round((w - biases[..., None]) / scales[..., None]), 0.0, n_bins).astype(mx.uint32).flatten(-2, -1)
    qn = np.array(q)
    fluxo = ((qn[..., :, None] >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8).reshape(*qn.shape[:-1], -1, 32)
    out = np.zeros(fluxo.shape[:-1], dtype=np.uint32)
    for j in range(32):
        out |= fluxo[..., j].astype(np.uint32) << np.uint32(j)
    return mx.array(out)


AMORTECIMENTOS = (1e-2, 1e-1, 1.0)   # v4.3.1: 1e-2 e o do mlx-lm; os maiores so entram se a inversa der NaN


def inversa_da_hessiana(H, perm=None):
    """Copia de compute_inverse_hessian (mlx_lm.quant.gptq), avaliada passo a passo para soltar cada intermediario
    (v4.3: no 72B cada matriz 29568^2 fp32 tem 3,5 GB). perm (act-order): permuta linhas e colunas antes do amortecimento.
    v4.3.1: se a inversa sair com NaN (Cholesky em fp32 de Hessiana mal condicionada, visto no Qwen2.5-1,5B com --sequencial),
    repete com amortecimento 10x e 100x maior. Com o primeiro valor o resultado e o mesmo de antes (regressao).
    H pode vir numa lista de um elemento ([H]): a funcao a retira, e a unica referencia passa a ser daqui (memoria).
    Matrizes grandes (>= 16384) sao guardadas no disco enquanto se calcula a inversa e so voltam se der NaN: no maximo
    2 matrizes vivas ao mesmo tempo."""
    if isinstance(H, list):
        H = H.pop()
    with mx.stream(mx.cpu):
        if perm is not None:
            H = H[perm][:, perm]
            mx.eval(H)
        diag = mx.arange(H.shape[0])
        d0 = mx.diag(H)
        media = mx.mean(d0)
        mx.eval(d0, media)
        grande = H.shape[0] >= 16384
        reserva = None
        for fator in AMORTECIMENTOS:
            if H is None:
                H = mx.load(reserva)
            H[diag, diag] = d0 + fator * media
            mx.eval(H)
            if grande:
                if reserva is None:
                    fd, reserva = tempfile.mkstemp(suffix=".npy", prefix="hessiana-")
                    os.close(fd)
                mx.save(reserva, H)
            L = mx.linalg.cholesky(H)
            mx.eval(L)
            if grande:
                H = None
            Hi = mx.linalg.cholesky_inv(L)
            mx.eval(Hi)
            del L
            Hinv = mx.linalg.cholesky(Hi, upper=True)
            mx.eval(Hinv)
            del Hi
            if not bool(mx.isnan(Hinv).any().item()):
                break
            print(f"   !! Hinv com NaN com amortecimento {fator:g}; repetindo com mais", flush=True)
            del Hinv
        else:
            print("   !! Hinv com NaN mesmo com amortecimento 1,0", flush=True)
        if fator != AMORTECIMENTOS[0]:
            print(f"   [amortecimento {fator:g} usado]", flush=True)
        if reserva:
            os.remove(reserva)
        del H
        return Hinv


def fazer_erro(bits):
    n_bins = 2**bits - 1

    @mx.compile
    def gptq_error(w, d, scales, biases):  # copia de gptq_error (mlx_lm.quant.gptq)
        q = mx.clip(mx.round((w - biases) / scales), 0.0, n_bins)
        q = scales * q + biases
        return (w - q) / d

    return gptq_error


CACHE_LACO = int(3e9)   # v4.3: cache do MLX durante o laco das colunas (cada atualizacao regrava W; sem cache fica ~3x mais lento)


def _cache_laco():
    ant = mx.set_cache_limit(CACHE_LACO)
    if ant > CACHE_LACO:                                  # nunca reduz um limite maior (gptq_camada.py roda sem limite)
        mx.set_cache_limit(ant)
    return ant


def _cache_volta(ant):
    mx.set_cache_limit(ant)
    mx.clear_cache()


def quantizar_linear(lin, H, bits, group_size, erro, Hinv=None, perm=None):
    """Copia do laco de quantizacao de gptq_quantize para uma camada linear. Devolve (camada quantizada, NaN em Hinv).
    Hinv pode vir pronta (Hessiana compartilhada, v4.3). perm != None: act-order (v4.3), ver quantizar_linear_act_order."""
    if Hinv is None:
        Hinv = inversa_da_hessiana(H, perm)
    mx.eval(Hinv)
    n_nan = int(mx.isnan(Hinv).sum().item())
    if perm is not None:
        return quantizar_linear_act_order(lin, Hinv, perm, bits, group_size, erro), n_nan
    ant = _cache_laco()
    orig_type = lin.weight.dtype
    W = lin.weight.astype(mx.float32)
    all_scales, all_biases = [], []
    for i in range(0, W.shape[-1], group_size):
        j = i + group_size
        Wl = W[..., i:j]
        err = mx.zeros_like(Wl)
        _, scales, biases = mx.quantize(Wl, bits=bits, group_size=group_size)
        all_scales.append(scales)
        all_biases.append(biases)
        for k in range(group_size):
            k += i
            w = W[..., k : k + 1]
            d = Hinv[k, k]
            e = erro(w, d, scales, biases)
            W[..., k:j] -= e @ Hinv[k : k + 1, k:j]
            err[..., k - i : k - i + 1] = e
            mx.eval(err, W)
        W[..., j:] -= err @ Hinv[i:j, j:]
    scales = mx.concatenate(all_scales, axis=-1)
    biases = mx.concatenate(all_biases, axis=-1)
    Wq = quantize(W, bits, scales, biases) if bits in (2, 4, 8) else empacotar(W, bits, scales, biases)
    camada = lin.to_quantized(bits=bits, group_size=group_size)
    camada.weight = Wq
    camada.scales = scales
    camada.biases = biases
    camada.set_dtype(orig_type)
    mx.eval(camada)
    del W
    _cache_volta(ant)
    return camada, n_nan


def _montar(lin, Wq, scales, biases, bits, group_size):
    camada = lin.to_quantized(bits=bits, group_size=group_size)
    orig_type = lin.weight.dtype
    camada.weight = Wq
    camada.scales = scales
    camada.biases = biases
    camada.set_dtype(orig_type)
    mx.eval(camada)
    return camada


def quantizar_linear_act_order(lin, Hinv, perm, bits, group_size, erro):
    """GPTQ com act-order e grupos estaticos (v4.3; como static_groups do AutoGPTQ): as escalas/vieses de cada grupo saem de
    W ORIGINAL na ordem natural das colunas (mantem o formato de grupos contiguos do mx.quantize); as colunas sao processadas
    na ordem perm (diag(H) decrescente), cada uma com a escala do seu grupo original; Hinv ja e a da Hessiana permutada."""
    ant = _cache_laco()
    W0 = lin.weight.astype(mx.float32)
    _, scales, biases = mx.quantize(W0, bits=bits, group_size=group_size)
    scales, biases = scales.astype(mx.float32), biases.astype(mx.float32)
    perm_np = np.array(perm)
    W = W0[:, perm]
    del W0
    n = W.shape[-1]
    for i in range(0, n, group_size):
        j = min(i + group_size, n)
        err = mx.zeros_like(W[..., i:j])
        for k in range(i, j):
            g = int(perm_np[k]) // group_size
            w = W[..., k : k + 1]
            d = Hinv[k, k]
            e = erro(w, d, scales[:, g : g + 1], biases[:, g : g + 1])
            W[..., k:j] -= e @ Hinv[k : k + 1, k:j]
            err[..., k - i : k - i + 1] = e
            mx.eval(err, W)
        W[..., j:] -= err @ Hinv[i:j, j:]
    inv = mx.array(np.argsort(perm_np))
    W = W[:, inv]
    Wq = quantize(W, bits, scales, biases) if bits in (2, 4, 8) else empacotar(W, bits, scales, biases)
    camada = _montar(lin, Wq, scales, biases, bits, group_size)   # escalas fp32 -> dtype original, como no caminho padrao
    del W
    _cache_volta(ant)
    return camada


def quantizar_bloco(camada, acts, bits, group_size, modo, erro, sequencial=False, act_order=False, compartilhar=True,
                    despejar=False):
    """Quantiza um bloco com GPTQ (v4.3). Devolve (ativacoes para o proximo bloco, NaN em Hinv).
    despejar (v4.3.3, so sem sequencial): as saidas do bloco original ficam no disco enquanto o bloco e quantizado e voltam no
    fim, e as entradas (acts) sao soltas depois da passada de calibracao (valores identicos; ~4 GB a menos no 72B).
    compartilhar: uma Hessiana por entrada distinta (matematica identica; menos memoria e uma inversa so).
    sequencial: as ativacoes passadas adiante sao as do bloco JA QUANTIZADO (GPTQ do artigo); senao, as do original (mlx-lm).
    act_order: colunas por diag(H) decrescente, grupos estaticos."""
    assert not getattr(camada, "use_sliding", False), "janela deslizante nao suportada"
    folhas = tree_flatten(camada.leaf_modules(), is_leaf=nn.Module.is_module)
    lider, capt = {}, []
    for k, m in folhas:
        if type(m) not in TIPOS_GPTQ:
            continue
        grupo = MESMA_ENTRADA.get(k) if compartilhar else None
        acumula = grupo is None or grupo not in lider
        c = Captura(m, modo, acumula)
        if grupo is not None and acumula:
            lider[grupo] = c
        capt.append((k, c, lider.get(grupo, c) if grupo is not None else c))
    camada.update_modules(tree_unflatten([(k, c) for k, c, _ in capt]))
    novas = []
    tmp = tempfile.TemporaryDirectory() if (despejar and not sequencial) else None
    for h in acts:
        y = camada(h, create_attention_mask(h, None), None)
        if tmp is not None:                               # saida do original no disco ate o fim do bloco (memoria)
            mx.eval([y] + [c.H for _, c, _ in capt if c.acumula])
            arq = str(Path(tmp.name) / f"y{len(novas)}.safetensors")
            mx.save_safetensors(arq, {"y": y})
            novas.append(arq)
            del y
        elif sequencial:                                    # a saida do original nao e usada: so as Hessianas (memoria)
            mx.eval([c.H for _, c, _ in capt if c.acumula])
            del y
        else:
            novas.append(y)
            mx.eval(novas[-1], [c.H for _, c, _ in capt if c.acumula])
    if tmp is not None:                                   # sem sequencial as entradas nao sao mais usadas: soltas aqui (o
        for i in range(len(acts)):                        # chamador as troca pelas saidas logo depois; mesma lista)
            acts[i] = None
        mx.clear_cache()
    quant, total_nan, prontas = [], 0, {}
    for k, c, dono in capt:
        chave = id(dono)
        if chave not in prontas:
            perm = mx.argsort(-mx.diag(dono.H)) if act_order else None
            if perm is not None:
                mx.eval(perm)
            caixa = [dono.H]
            dono.H = None                                 # a Hessiana so vive dentro da inversa (memoria)
            for _, c2, d2 in capt:
                if d2 is dono:
                    c2.H = None
            restantes = sum(1 for _, _, d in capt if id(d) == chave)
            prontas[chave] = (inversa_da_hessiana(caixa, perm), perm, restantes)
        Hinv, perm, rest = prontas[chave]
        lin, n = quantizar_linear(c.modulo, None, bits, group_size, erro, Hinv=Hinv, perm=perm)
        total_nan += n
        if n:
            print(f"   !! {k}: Hinv com {n} NaN", flush=True)
        quant.append((k, lin))
        c.H = None
        c.modulo = None                                   # solta o peso original desta projecao (memoria)
        mx.clear_cache()
        rest -= 1
        if rest == 0:                                     # ultima camada que usa esta Hinv: solta Hinv e a Hessiana
            dono.H = None
            del prontas[chave]
        else:
            prontas[chave] = (Hinv, perm, rest)
        del Hinv
    camada.update_modules(tree_unflatten(quant))
    if tmp is not None:
        novas = [mx.load(a)["y"] for a in novas]
        mx.eval(novas)
        tmp.cleanup()
    if sequencial:
        novas = []
        for h in acts:
            novas.append(camada(h, create_attention_mask(h, None), None))
            mx.eval(novas[-1])
    return novas, total_nan


def vigiar(piso_gb):
    def f():
        while True:
            if psutil.virtual_memory().available < piso_gb * GB:
                print(f"\n[ABORTADO] memoria disponivel < {piso_gb} GB", flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=f, daemon=True).start()


def quantizar_camada_a_camada(model, lotes, bits, group_size, fallback_bits, fallback_group_size, modo, erro,
                              sequencial=False, act_order=False):
    interno = model.model
    acts = [interno.embed_tokens(b) for b in lotes]
    mx.eval(acts)
    total_nan = 0
    for idx, camada in enumerate(tqdm(interno.layers, desc="Camadas")):
        acts, n = quantizar_bloco(camada, acts, bits, group_size, modo, erro, sequencial, act_order)
        total_nan += n
        mx.clear_cache()
    if hasattr(model, "lm_head") and type(model.lm_head) in TIPOS_GPTQ:     # modelos sem embedding amarrado
        c = Captura(model.lm_head, modo)
        for h in acts:
            c(interno.norm(h))
            mx.eval(c.H)
        perm = mx.argsort(-mx.diag(c.H)) if act_order else None
        lin, n = quantizar_linear(c.modulo, c.H, bits, group_size, erro, perm=perm)
        total_nan += n
        model.lm_head = lin
    config = {"bits": bits, "group_size": group_size}
    reserva = {"bits": fallback_bits, "group_size": fallback_group_size}
    q = []
    for k, l in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if hasattr(l, "to_quantized"):                    # embedding (e o que sobrar) como no mlx-lm
            config[k] = reserva
            q.append((k, l.to_quantized(**reserva)))
    if q:
        model.update_modules(tree_unflatten(q))
    return model, config, total_nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", "-m", required=True)
    ap.add_argument("--mlx-path", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--fallback-bits", type=int, default=6)
    ap.add_argument("--fallback-group-size", type=int, default=64)
    ap.add_argument("--num-samples", type=int, default=-1)
    ap.add_argument("--sequence-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--hessiana", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--piso-gb", type=float, default=2.5)
    ap.add_argument("--sequencial", action="store_true", help="v4.3: ativacoes do bloco quantizado")
    ap.add_argument("--act-order", action="store_true", help="v4.3: colunas por diag(H) decrescente, grupos estaticos")
    a = ap.parse_args()
    vigiar(a.piso_gb)
    t0 = time.time()

    mx.random.seed(a.seed)                                # mesma ordem do mlx-lm: semente, carga do modelo, dados
    model, tok, config = load(a.model, lazy=True, return_config=True)
    dados = load_data(tok, a.num_samples, a.sequence_length)
    lotes = [dados[s : s + 8] for s in range(0, dados.shape[0], 8)]
    print(f"{a.model}: {dados.shape[0]} amostras, {len(lotes)} lotes, Hessiana {a.hessiana}", flush=True)

    model, config["quantization"], n_nan = quantizar_camada_a_camada(
        model, lotes, a.bits, a.group_size, a.fallback_bits, a.fallback_group_size, a.hessiana, fazer_erro(a.bits),
        a.sequencial, a.act_order)
    print(f"Quantized model with {compute_bits_per_weight(model):.3f} bits per weight.", flush=True)
    save(a.mlx_path, a.model, model, tok, config)
    print(f"[camada_a_camada] pico MLX {mx.get_peak_memory() / GB:.2f} GB; NaN em Hinv: {n_nan}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
