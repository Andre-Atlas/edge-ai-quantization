"""Testes do SGQ (sgq.py; protocolo-v4, etapa 8). Sem baixar modelos: usa um Qwen3 minusculo com pesos aleatorios.

  python experimentos/testes_v4.py
Cobre: custo em bytes contra o mx.quantize real; regularizacao e fecho convexo; alocacao (orcamento, extremos, determinismo,
preferencia pelo sensivel); sensibilidade num modelo pequeno; REGRESSAO: com bits uniformes o SGQ reproduz bit a bit o
gptq_camada.py fp32; e bits mistos com formato correto por modulo.
"""
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gptq_camada as G  # noqa: E402
import sgq as S  # noqa: E402

falhas = []


def checar(nome, ok, detalhe=""):
    print(("PASSOU " if ok else "FALHOU ") + nome + (": " + detalhe if detalhe else ""), flush=True)
    if not ok:
        falhas.append(nome)


# ---------- custo em bytes
mx.random.seed(0)
w = mx.random.normal((128, 256)).astype(mx.bfloat16)   # escalas e vieses em 16 bits, como nos modelos bf16
ok = True
for b in (2, 3, 4, 8):
    wq, s, bi = mx.quantize(w, bits=b, group_size=64)
    ok &= (wq.nbytes + s.nbytes + bi.nbytes) == S.bytes_grupo(w.size, b, 64)
checar("bytes_grupo = bytes reais do mx.quantize (2,3,4,8 bits)", ok)

# ---------- regularizar e fecho
checar("regularizar: perda nao crescente com os bits e >= 0",
       S.regularizar({2: 0.5, 3: 0.6, 4: -0.1}) == {4: 0.0, 3: 0.6, 2: 0.6})
checar("fecho descarta ponto acima da reta", S.fecho([(1, 10), (2, 9.5), (3, 0)]) == [(1, 10), (3, 0)])
checar("fecho mantem ponto convexo", S.fecho([(1, 10), (2, 2), (3, 0)]) == [(1, 10), (2, 2), (3, 0)])

# ---------- alocacao
GS = 64
chaves = [f"{i}:{k}" for i in range(3) for k in ("a", "b")]
n_pesos = {k: 4096 for k in chaves}
# a:  muito sensivel; b: quase indiferente; blocos 1 e 2 iguais ao 0
perda = {k: ({2: 5.0, 3: 1.0, 4: 0.2} if k.endswith("a") else {2: 0.05, 3: 0.02, 4: 0.01}) for k in chaves}
tot = sum(n_pesos.values())
for nominal in (2.0, 2.5, 3.0, 3.5, 4.0):
    orc = S.orcamento_bytes(tot, nominal, GS)
    al = S.alocar(chaves, n_pesos, perda, [2, 3, 4], GS, orc)
    usado = sum(S.bytes_grupo(n_pesos[k], b, GS) for k, b in al.items())
    checar(f"alocar respeita o orcamento ({nominal} bits)", usado <= orc + 1e-6 and usado > orc - S.bytes_grupo(4096, 4, GS), f"{usado:.0f}/{orc:.0f}")
checar("alocar no minimo = tudo em 2 bits", set(S.alocar(chaves, n_pesos, perda, [2, 3, 4], GS, S.orcamento_bytes(tot, 2.0, GS)).values()) == {2})
checar("alocar no maximo = tudo em 4 bits", set(S.alocar(chaves, n_pesos, perda, [2, 3, 4], GS, S.orcamento_bytes(tot, 4.0, GS)).values()) == {4})
al = S.alocar(chaves, n_pesos, perda, [2, 3, 4], GS, S.orcamento_bytes(tot, 3.0, GS))
checar("alocar a 3 bits nominais: sensiveis sobem, indiferentes descem",
       all(al[k] >= 3 for k in chaves if k.endswith("a")) and all(al[k] == 2 for k in chaves if k.endswith("b")) and
       any(al[k] == 4 for k in chaves), str(al))
checar("alocar e determinista", al == S.alocar(chaves, n_pesos, perda, [2, 3, 4], GS, S.orcamento_bytes(tot, 3.0, GS)))
try:
    S.alocar(chaves, n_pesos, perda, [2, 3, 4], GS, 1.0)
    checar("alocar com orcamento menor que o minimo levanta ValueError", False)
except ValueError:
    checar("alocar com orcamento menor que o minimo levanta ValueError", True)
perda_igual = {k: {2: 0.3, 3: 0.2, 4: 0.1} for k in chaves}
a1 = S.alocar(chaves, n_pesos, perda_igual, [3, 4], GS, S.orcamento_bytes(tot, 3.5, GS))
checar("empate: sobem os primeiros blocos (ordem das chaves)", [a1[k] for k in chaves] == [4, 4, 4, 3, 3, 3] or
       [a1[k] for k in chaves][:3] == [4, 4, 4], str([a1[k] for k in chaves]))

# ---------- modelo minusculo
def novo_modelo(seed=0):
    mx.random.seed(seed)
    args = qwen3.ModelArgs(model_type="qwen3", hidden_size=128, num_hidden_layers=2, intermediate_size=256,
                           num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=256, num_key_value_heads=2,
                           max_position_embeddings=256, head_dim=32, tie_word_embeddings=True, rope_theta=10000.0)
    m = qwen3.Model(args)
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    return m


mx.random.seed(1)
lotes = [mx.random.randint(0, 256, (8, 64)) for _ in range(2)]
m = novo_modelo()
sens, npw, base = S.medir_sensibilidade(m, [lotes[0][:2], lotes[0][2:4]], [2, 3, 4], 64)
checar("sensibilidade: 14 projecoes x 3 larguras, finitas", len(sens) == 14 and all(np.isfinite(list(v.values())).all() for v in sens.values()))
checar("sensibilidade: 2 bits perde mais que 4 bits na maioria das projecoes",
       sum(v[2] >= v[4] for v in sens.values()) >= 10, f"{sum(v[2] >= v[4] for v in sens.values())}/14")
w0 = np.array(m.model.layers[0].self_attn.q_proj.weight.astype(mx.float32))
checar("sensibilidade restaura os pesos", np.array_equal(w0, np.array(novo_modelo().model.layers[0].self_attn.q_proj.weight.astype(mx.float32))))

# REGRESSAO: SGQ uniforme == gptq_camada fp32
def tensores(modelo):
    return {k: np.array(v.astype(mx.float32)) if v.dtype in (mx.bfloat16, mx.float16) else np.array(v)
            for k, v in tree_flatten(modelo.parameters())}


for b in (4, 3):
    ref, _, _ = G.quantizar_camada_a_camada(novo_modelo(), lotes, b, 64, 6, 64, "fp32", G.fazer_erro(b))
    m2 = novo_modelo()
    aloc = {f"{i}:{k}": b for i, c in enumerate(m2.model.layers) for k, _ in S.lineares(c)}
    out, cfg, nan = S.quantizar_sgq(m2, lotes, aloc, 64, 4, 6, 64)
    ta, tb = tensores(ref), tensores(out)
    checar(f"regressao uniforme {b} bits: tensores identicos ao gptq_camada fp32",
           ta.keys() == tb.keys() and all(np.array_equal(ta[k], tb[k]) for k in ta), f"{len(ta)} tensores; NaN {nan}")

# bits mistos: formato por modulo e config
m3 = novo_modelo()
aloc = {f"{i}:{k}": (2, 3, 4)[(i + j) % 3] for i, c in enumerate(m3.model.layers) for j, (k, _) in enumerate(S.lineares(c))}
out, cfg, nan = S.quantizar_sgq(m3, lotes, aloc, 64, 4, 6, 64)
ok = nan == 0
for chave, b in aloc.items():
    i, k = chave.split(":")
    lin = S._modulo(out.model.layers[int(i)], k)
    ok &= isinstance(lin, nn.QuantizedLinear) and lin.bits == b and cfg[f"model.layers.{i}.{k}"]["bits"] == b
    ok &= lin.weight.shape[-1] == (lin.scales.shape[-1] * 64 * b) // 32
checar("bits mistos: cada modulo quantizado com seus bits e config por modulo", ok)
y = out(lotes[0])
mx.eval(y)
checar("modelo de bits mistos roda e produz logits finitos", bool(mx.isfinite(y).all().item()))
resumo = S.resumo_alocacao(aloc, npw, 64)
checar("resumo_alocacao: fracoes somam 1", abs(sum(resumo["fracao_de_pesos_por_bits"].values()) - 1) < 1e-9)

# cache da sensibilidade: ida e volta por JSON (chaves de bits viram texto) da a mesma alocacao
import json  # noqa: E402
volta = {k: {int(b): v for b, v in d.items()} for k, d in json.loads(json.dumps(sens)).items()}
orc = S.orcamento_bytes(sum(npw.values()), 3.0, 64)
checar("cache da sensibilidade: alocacao identica apos JSON",
       S.alocar(list(npw), npw, sens, [2, 3, 4], 64, orc) == S.alocar(list(npw), npw, volta, [2, 3, 4], 64, orc))

print(f"\n{len(falhas)} falha(s)" + (f": {falhas}" if falhas else ""))
sys.exit(1 if falhas else 0)
