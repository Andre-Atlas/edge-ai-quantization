"""Avaliacao por streaming (protocolo-v4, secao 3.2; etapa 9): NLL por janela do WikiText-2 passando TODAS as janelas por uma
camada de cada vez, para modelos cujos pesos nao cabem na RAM (Qwen2.5-32B/72B). Serve ao bf16 e ao quantizado (mesmo caminho).

  python experimentos/avaliar_stream.py DIRETORIO_DO_MODELO --saida nll.npy [--janelas 48] [--piso-gb 2.5]

Os pesos ficam preguicosos (mlx_lm.load lazy=True): cada camada e lida do disco quando a primeira janela passa por ela e e
descartada depois da ultima. As janelas sao as mesmas de avaliar.nll_por_janela (blocos de 2048 tokens do teste, em ordem);
--janelas N usa as N primeiras (-1 = todas). Imprime PPL e tempo. Mesma conta de avaliar.py: x[:, :-1] -> logits em float32.
"""
import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gptq_camada import vigiar  # noqa: E402
from mlx_lm.models.base import create_attention_mask  # noqa: E402
from mlx_lm.utils import load  # noqa: E402


def nll_stream(model, tok, n_janelas=48, seq_len=2048):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = mx.array(tok.encode("\n\n".join(ds["text"])))
    n = (ids.size // seq_len) * seq_len
    blocos = ids[:n].reshape(-1, seq_len)
    if n_janelas > 0:
        blocos = blocos[:n_janelas]
    interno = model.model
    acts = [interno.embed_tokens(blocos[i : i + 1, :-1]) for i in range(blocos.shape[0])]
    mx.eval(acts)
    for idx in range(len(interno.layers)):
        camada = interno.layers[idx]
        for j in range(len(acts)):
            acts[j] = camada(acts[j], create_attention_mask(acts[j], None), None)
            mx.eval(acts[j])
        interno.layers[idx] = None                       # solta os pesos da camada
        del camada
        mx.clear_cache()
    por_janela = []
    for j in range(len(acts)):
        h = interno.norm(acts[j])
        logits = (model.lm_head(h) if hasattr(model, "lm_head") else interno.embed_tokens.as_linear(h)).astype(mx.float32)
        x = blocos[j : j + 1]
        nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, x[:, 1:, None], axis=-1).squeeze(-1)
        por_janela.append(mx.mean(nll).item())
        del logits, nll, h
        mx.clear_cache()
    return np.array(por_janela)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--janelas", type=int, default=48)
    ap.add_argument("--piso-gb", type=float, default=2.5)
    a = ap.parse_args()
    vigiar(a.piso_gb)
    t0 = time.time()
    mx.set_cache_limit(int(1e9))
    model, tok = load(a.modelo, lazy=True)
    nll = nll_stream(model, tok, a.janelas)
    np.save(a.saida, nll)
    print(f"{a.modelo}: {len(nll)} janelas; PPL {np.exp(nll.mean()):.5f}; pico {mx.get_peak_memory() / 1e9:.1f} GB; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
