# Experimentos

Pipeline para quantizar e avaliar LLMs pequenos no Apple Silicon com [mlx-lm](https://github.com/ml-explore/mlx-lm).

## Ambiente
Python **3.14.9** gerenciado por [`uv`](https://docs.astral.sh/uv/) (0.13.5). Versões travadas em `uv.lock`.

```bash
uv sync
```

Python 3.15 não é usado: o `torch` 2.14.1 ainda não publica wheels para ele.

## Rodar
```bash
uv run python experimentos/rodar.py --modelo Qwen/Qwen3-0.6B --metodo fp
uv run python experimentos/rodar.py --modelo Qwen/Qwen3-0.6B --metodo rtn  --bits 4
uv run python experimentos/rodar.py --modelo Qwen/Qwen3-0.6B --metodo gptq --bits 4
uv run python experimentos/rodar.py --modelo Qwen/Qwen3-0.6B --metodo awq  --bits 4
uv run python experimentos/rodar.py --modelo Qwen/Qwen3-0.6B --metodo dwq  --bits 4
```
Cada execução acrescenta uma linha em `resultados/resultados.csv` e apaga o modelo quantizado (use `--manter` para guardá-lo em `modelos/`, ignorado pelo git).

## Métricas
- `ppl_wikitext2`: perplexidade no conjunto de **teste** do WikiText-2 (raw), janelas de 2048 tokens sem sobreposição ([`avaliar.py`](avaliar.py)).
- `prefill_tps` / `decode_tps` (± desvio-padrão): prompt de 512 tokens, 128 gerados, 5 repetições após 1 de aquecimento.
- `pico_memoria_gb`: pico de memória de GPU/unificada medido pelo MLX durante a geração.
- `tamanho_gb`: tamanho em disco do modelo.

## Cuidados
- Calibração (AWQ/GPTQ): `calibration_v5` (baixado automaticamente pelo mlx-lm), distinto do conjunto de avaliação.
- **Piloto** (Qwen3-0.6B, 4 bits, uma execução cada): ainda não há repetições nem benchmarks de tarefas; os números servem para validar o pipeline, não para conclusões.
- Energia (`powermetrics`, exige `sudo`) ainda não está instrumentada.

## Memória: por que o Mac travou e como isso é evitado

**Incidente (22/10/2026, 13:34 e 13:51):** o Mac congelou duas vezes e precisou ser reiniciado durante uma medição com **3 avaliações em paralelo**. O log do kernel mostra dezenas de `IOGPUFamily ... <python3.14> failed to prepare memory status = 0xE00002BE` (sem recursos) com ~19 GB alocados na GPU, seguidas de `WindowServer ... Watchdog ... display 1 regained readiness after 12.55s`: a GPU (memória unificada) esgotou e a interface do macOS, que também depende dela, parou.

**Causas:**
1. `avaliar.py` calculava a perplexidade em lotes de 4 janelas de 2048 tokens. Com vocabulário de ~152 mil tokens, os logits em float32 + temporários ocupavam **~12 GB por processo**, mesmo num modelo de 0,6B.
2. A estimativa de memória da matriz considerava só os pesos (~3,6 GB por job) e liberou 3 jobs simultâneos (~37 GB pedidos num Mac de 24 GB).
3. O processo avaliador segurava o modelo carregado enquanto o lm-eval carregava outra cópia; o mlx-lm ainda fixa memória na GPU (`set_wired_limit`), que o macOS não consegue recuperar.
4. Com o Mac em uso normal (Teams, Outlook, Chrome, Claude, Spotlight), sobram só ~11 GB livres.

**Prevenção (já aplicada):**
- Perplexidade **uma janela por vez** com `mx.clear_cache()` a cada passo: pico medido caiu de ~12 GB para **3,7 GB** no Qwen3-0.6B, com PPL idêntica (20,9669).
- **Teto de memória por processo** (`mx.set_memory_limit` = pesos + 4 GB; ajustável por `EAQ_LIMITE_GPU_GB`) e cache do MLX limitado a 1 GB.
- Modelo liberado (`del` + `gc` + `mx.clear_cache()`) antes do lm-eval; lm-eval com `--batch-size 4`.
- DWQ com `--grad-checkpoint` (só recalcula ativações; não muda o resultado).
- `matriz.py`: **serial por padrão** (`--workers 1`); estimativa conservadora (pesos × 1,5 + 4 GB; DWQ pesos × 3 + 4 GB); orçamento de 12 GB; e **não inicia nenhum job sem memória livre real suficiente** (pesos + 6 GB), esperando e avisando no log em vez de arriscar travar.

**Recomendação de uso:** rodar a matriz com o Mac ocioso (fechar Teams, Outlook, Chrome), sobretudo para SmolLM3-3B, Llama-3.2-3B e Qwen3-4B. A fase de velocidade já exige máquina ociosa de qualquer forma. Paralelismo na mesma GPU não compensa o risco nesta máquina.

## Documentação da execução da etapa 4 (atualizada em 25/10/2026)

- `metodologia/caderno-de-laboratorio.md` — cronologia completa (cada passo, motivo, evidência), registro de decisões, incidentes e correções de curso, e-mails de aviso.
- `experimentos/LOGICA-QUANTIZACAO.md` — lógica do código: alterações em `rodar.py`, `matriz.py`, `matriz.json`, `analise.py`; ferramentas novas (`gptq_camada.py`, `awq_liberar.py`, `dwq_sublote.py`, `testar_hessiana.py`, `medir_pico_quant.py`, `perfil_awq.py`, `comparar_gptq.py`, `analise_h3_nll.py`); fórmulas do guarda de memória; validações de equivalência; checksums SHA-256.
- `experimentos/resultados/backups/` — cópias do CSV e dos arquivos de configuração antes de cada alteração de dados.
- Regra do projeto: **todo passo novo (execução, alteração de código ou de dados, decisão) é registrado no caderno e, se mudar a lógica, em `LOGICA-QUANTIZACAO.md`**.

## Etapas 8 e 9: SGQ, GPTQ+ e Qwen2.5-72B por streaming (19–23/11/2026)

A lógica e as validações estão em `LOGICA-QUANTIZACAO.md` (seções 10–13), e a cronologia nas Fases 27–43 do caderno.

```bash
# GPTQ+ (3 bits, grupo 64, Hessiana fp32) num modelo que cabe na RAM
.venv/bin/python experimentos/gptq_camada.py --model Qwen/Qwen3-0.6B --mlx-path /tmp/q06 --bits 3 --seed 0 --hessiana fp32 --sequencial --act-order
# modelo que nao cabe: uma camada por arquivo; ensaio de memoria com --max-camadas 2; --retomar reaproveita camadas gravadas
.venv/bin/python experimentos/gptq_stream.py --model Qwen/Qwen2.5-72B --mlx-path experimentos/modelos/etapa9/Qwen2.5-72B-seqact-3b-g64-s0 --bits 3 --seed 0 --hessiana fp32 --sequencial --act-order --retomar
# NLL por janela por streaming (bf16 ou quantizado; 48 janelas)
.venv/bin/python experimentos/avaliar_stream.py experimentos/modelos/etapa9/Qwen2.5-72B-seqact-3b-g64-s0 --saida experimentos/resultados/etapa9/Qwen2.5-72B-seqact-3b-48.npy --janelas 48
# fila completa do 72B (quantizacao com retomada, avaliacao, veredito em resultados/etapa9/veredito-72b.md)
experimentos/executar_72b.sh seqact base
# regressoes bit a bit
.venv/bin/python experimentos/testes_v4.py && .venv/bin/python experimentos/testes_v4b.py && .venv/bin/python experimentos/testes_v4c.py
```

Cuidados (72B):
- o pico MLX ficou em 14–15 GB;
- a trava aborta abaixo de 2,5 GB livres (1,5 GB na base);
- a quantização leva ~11 h para cada método e a avaliação ~13 min;
- feche apps pesados (Ollama, IDEs) antes de rodar;
- use `.venv/bin/python`, porque o python do sistema não tem o psutil.

