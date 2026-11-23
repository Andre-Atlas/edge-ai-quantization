"""GPTQ camada a camada com ESCRITA POR CAMADA (protocolo-v4.2, etapa 9): a mesma quantizacao de gptq_camada.py, mas cada camada
quantizada vai para o disco e e descartada, para modelos cujo resultado nao cabe na RAM (Qwen2.5-32B/72B).

  python experimentos/gptq_stream.py --model DIR_OU_ID --mlx-path DESTINO --bits 3 --hessiana fp32 [--seed 0] [--piso-gb 2.5]

Reaproveita de gptq_camada.py a Captura, quantizar_linear, empacotar e fazer_erro (nada reescrito). Saida: um arquivo
model-LNNNNN.safetensors por bloco + model-extras.safetensors (embedding a 6 bits, norma final, lm_head se houver) + config.json
com "quantization" igual ao de gptq_camada.py. Carrega-se com mlx_lm.load (pastas comuns) e avalia-se com avaliar_stream.py.
Regressao: com o mesmo modelo, seed e bits, os tensores devem ser identicos aos de gptq_camada.py (testes_v4b.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.quant.utils import load_data
from mlx_lm.utils import load, save_config
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gptq_camada as G  # noqa: E402


LINHAS_POR_BLOCO = 16384


def quantizar_linear_em_linhas(lin, H, bits, group_size, erro, perm=None, linhas=LINHAS_POR_BLOCO):
    """GPTQ de uma linear grande em blocos de LINHAS (v4.3.2): a mesma Hinv (e perm) para todos os blocos. No GPTQ cada linha
    de saida e quantizada independentemente das outras (o erro so se propaga entre colunas da mesma linha; os grupos sao ao
    longo das colunas), entao o resultado e o mesmo de uma vez so (testes_v4c.py confere bit a bit). Motivo: o lm_head do
    Qwen2.5-72B (152064 x 8192 = 1,25 bi de pesos, 5x a maior projecao interna) estourava a memoria inteiro (W em fp32 e o
    empacotamento de 3 bits em numpy)."""
    Hinv = G.inversa_da_hessiana(H, perm)
    mx.eval(Hinv)
    n_nan = int(mx.isnan(Hinv).sum().item())
    W = lin.weight
    partes = []
    for r in range(0, W.shape[0], linhas):
        sub = nn.Linear(W.shape[1], min(linhas, W.shape[0] - r), bias=False)
        sub.weight = W[r : r + linhas]
        q, _ = G.quantizar_linear(sub, None, bits, group_size, erro, Hinv=Hinv, perm=perm)
        partes.append({k: v for k, v in tree_flatten(q.parameters())})
        del sub, q
        mx.clear_cache()
    out = lin.to_quantized(bits=bits, group_size=group_size)
    for k in ("weight", "scales", "biases"):
        setattr(out, k, mx.concatenate([p[k] for p in partes], axis=0))
    if getattr(lin, "bias", None) is not None:
        out.bias = lin.bias
    mx.eval(out)
    return out, n_nan


def quantizar_stream(model, lotes, bits, group_size, fallback_bits, fallback_group_size, modo, erro, destino,
                     sequencial=False, act_order=False, max_camadas=None, caminho=None, retomar=False):
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    interno = model.model
    acts = [interno.embed_tokens(b) for b in lotes]
    mx.eval(acts)
    interno.embed_tokens = None                           # 2,5 GB no 72B; relida do disco no fim (mesmos valores)
    if hasattr(model, "lm_head"):
        model.lm_head = None                              # idem (lm_head nao amarrado)
    mx.clear_cache()
    total_nan = 0
    n_cam = len(interno.layers) if max_camadas is None else min(max_camadas, len(interno.layers))
    for idx in tqdm(range(n_cam), desc="Camadas"):
        camada = interno.layers[idx]
        arq = destino / f"model-L{idx:05d}.safetensors"
        if retomar and arq.exists():                      # RETOMADA: camada ja quantizada numa execucao anterior
            if sequencial:                                # passa adiante a saida do bloco quantizado salvo
                nn.quantize(camada, group_size, bits, class_predicate=lambda _, m: isinstance(m, nn.Linear))
                pre = f"model.layers.{idx}."
                camada.load_weights([(k[len(pre):], v) for k, v in mx.load(str(arq)).items()])
            novas = []
            for h in acts:
                novas.append(camada(h, create_attention_mask(h, None), None))
                mx.eval(novas[-1])
            interno.layers[idx] = None
            del camada
            acts = novas
            mx.clear_cache()
            print(f"[camada {idx}] retomada do disco", flush=True)
            continue
        novas, n = G.quantizar_bloco(camada, acts, bits, group_size, modo, erro, sequencial, act_order, despejar=True)
        total_nan += n
        pesos = {f"model.layers.{idx}.{k}": v for k, v in tree_flatten(camada.parameters())}
        mx.eval(pesos)
        mx.save_safetensors(str(destino / f"model-L{idx:05d}.safetensors"), pesos, metadata={"format": "mlx"})
        interno.layers[idx] = None                        # descarta a camada (original e quantizada)
        del camada, pesos
        acts = novas
        mx.clear_cache()
        print(f"[camada {idx}] pico MLX ate aqui {mx.get_peak_memory() / G.GB:.2f} GB", flush=True)
    if max_camadas is not None:
        return None, total_nan
    fresco = load(caminho, lazy=True)[0]                  # embedding, norma final e lm_head lidos de novo, preguicosos
    interno.embed_tokens = fresco.model.embed_tokens
    if hasattr(fresco, "lm_head"):
        model.lm_head = fresco.lm_head
    extras = {}
    if hasattr(model, "lm_head") and type(model.lm_head) in G.TIPOS_GPTQ:
        c = G.Captura(model.lm_head, modo)
        for h in acts:
            c(interno.norm(h))
            mx.eval(c.H)
        acts = None                                       # nao mais usadas (~2 GB no 72B)
        mx.clear_cache()
        perm = mx.argsort(-mx.diag(c.H)) if act_order else None
        lin, n = quantizar_linear_em_linhas(c.modulo, [c.H], bits, group_size, erro, perm)
        c.H = None
        total_nan += n
        model.lm_head = lin
        extras.update({f"lm_head.{k}": v for k, v in tree_flatten(lin.parameters())})
    config = {"bits": bits, "group_size": group_size}
    reserva = {"bits": fallback_bits, "group_size": fallback_group_size}
    config["model.embed_tokens"] = reserva
    emb = interno.embed_tokens.to_quantized(**reserva)
    extras.update({f"model.embed_tokens.{k}": v for k, v in tree_flatten(emb.parameters())})
    extras.update({f"model.norm.{k}": v for k, v in tree_flatten(interno.norm.parameters())})
    mx.eval(extras)
    mx.save_safetensors(str(destino / "model-extras.safetensors"), extras, metadata={"format": "mlx"})
    return config, total_nan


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
    ap.add_argument("--hessiana", choices=["bf16", "fp32"], default="fp32")
    ap.add_argument("--piso-gb", type=float, default=2.5)
    ap.add_argument("--sequencial", action="store_true")
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--retomar", action="store_true", help="reaproveita model-LNNNNN.safetensors ja gravados (mesmos argumentos)")
    ap.add_argument("--max-camadas", type=int, default=None, help="ensaio de memoria: so as N primeiras camadas, sem salvar o modelo")
    a = ap.parse_args()
    G.vigiar(a.piso_gb)
    mx.set_cache_limit(int(5e8))                          # v4.3: cache do MLX limitado (memoria; nao muda o resultado)
    t0 = time.time()
    mx.random.seed(a.seed)
    model, tok, config = load(a.model, lazy=True, return_config=True)
    dados = load_data(tok, a.num_samples, a.sequence_length)
    lotes = [dados[s : s + 8] for s in range(0, dados.shape[0], 8)]
    print(f"{a.model}: {dados.shape[0]} amostras, {len(lotes)} lotes, Hessiana {a.hessiana}", flush=True)
    cq, n_nan = quantizar_stream(model, lotes, a.bits, a.group_size, a.fallback_bits, a.fallback_group_size, a.hessiana,
                                 G.fazer_erro(a.bits), a.mlx_path, a.sequencial, a.act_order, a.max_camadas, a.model,
                                 a.retomar)
    if a.max_camadas is not None:
        print(f"[ensaio] {a.max_camadas} camadas; pico MLX {mx.get_peak_memory() / G.GB:.2f} GB; {time.time() - t0:.0f} s", flush=True)
        return
    config["quantization"] = cq
    config["quantization_config"] = cq
    save_config(config, Path(a.mlx_path) / "config.json")
    tok.save_pretrained(a.mlx_path)
    print(f"[gptq_stream] pico MLX {mx.get_peak_memory() / G.GB:.2f} GB; NaN em Hinv: {n_nan}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
