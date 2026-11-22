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


def quantizar_stream(model, lotes, bits, group_size, fallback_bits, fallback_group_size, modo, erro, destino):
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    interno = model.model
    acts = [interno.embed_tokens(b) for b in lotes]
    mx.eval(acts)
    total_nan = 0
    for idx in tqdm(range(len(interno.layers)), desc="Camadas"):
        camada = interno.layers[idx]
        assert not getattr(camada, "use_sliding", False), "janela deslizante nao suportada"
        folhas = tree_flatten(camada.leaf_modules(), is_leaf=nn.Module.is_module)
        capt = [(k, G.Captura(m, modo)) for k, m in folhas if type(m) in G.TIPOS_GPTQ]
        camada.update_modules(tree_unflatten(capt))
        novas = []
        for h in acts:
            novas.append(camada(h, create_attention_mask(h, None), None))
            mx.eval(novas[-1], [c.H for _, c in capt])
        quant = []
        for k, c in capt:
            lin, n = G.quantizar_linear(c.modulo, c.H, bits, group_size, erro)
            total_nan += n
            if n:
                print(f"   !! camada {idx} {k}: Hinv com {n} NaN", flush=True)
            quant.append((k, lin))
            c.H = None
        camada.update_modules(tree_unflatten(quant))
        pesos = {f"model.layers.{idx}.{k}": v for k, v in tree_flatten(camada.parameters())}
        mx.eval(pesos)
        mx.save_safetensors(str(destino / f"model-L{idx:05d}.safetensors"), pesos, metadata={"format": "mlx"})
        interno.layers[idx] = None                        # descarta a camada (original e quantizada)
        del camada, pesos, quant, capt, folhas
        acts = novas
        mx.clear_cache()
    extras = {}
    if hasattr(model, "lm_head") and type(model.lm_head) in G.TIPOS_GPTQ:
        c = G.Captura(model.lm_head, modo)
        for h in acts:
            c(interno.norm(h))
            mx.eval(c.H)
        lin, n = G.quantizar_linear(c.modulo, c.H, bits, group_size, erro)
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
    a = ap.parse_args()
    G.vigiar(a.piso_gb)
    t0 = time.time()
    mx.random.seed(a.seed)
    model, tok, config = load(a.model, lazy=True, return_config=True)
    dados = load_data(tok, a.num_samples, a.sequence_length)
    lotes = [dados[s : s + 8] for s in range(0, dados.shape[0], 8)]
    print(f"{a.model}: {dados.shape[0]} amostras, {len(lotes)} lotes, Hessiana {a.hessiana}", flush=True)
    cq, n_nan = quantizar_stream(model, lotes, a.bits, a.group_size, a.fallback_bits, a.fallback_group_size, a.hessiana,
                                 G.fazer_erro(a.bits), a.mlx_path)
    config["quantization"] = cq
    config["quantization_config"] = cq
    save_config(config, Path(a.mlx_path) / "config.json")
    tok.save_pretrained(a.mlx_path)
    print(f"[gptq_stream] pico MLX {mx.get_peak_memory() / G.GB:.2f} GB; NaN em Hinv: {n_nan}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
