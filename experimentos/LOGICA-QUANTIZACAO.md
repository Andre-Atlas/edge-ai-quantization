# Lógica da quantização e das ferramentas de apoio — documentação técnica

> Documento de rastreabilidade do estudo. Descreve **o que o código faz**, **o que foi alterado ou criado em relação ao pipeline de 22/10/2026**, **por quê**, **como cada alteração foi validada** e **o que não está validado**. A cronologia dos passos está em `metodologia/caderno-de-laboratorio.md`; as regras de decisão do estudo, em `metodologia/protocolo-v2.md` (vigente, tag `protocolo-v2`) e `metodologia/protocolo.md` (v1, congelado na tag `protocolo-v1`); o estado de cada etapa, em `metodologia/processo.md`.
> Redigido em 25/10/2026, com o estado do código às ~17h. Os números vêm de `resultados/*.csv` e `logs/*.log`.

## 0. Ambiente e versões

| Item | Valor |
|---|---|
| Máquina | Apple M5 Pro, 24 GiB de memória unificada (`hw.memsize` = 25 769 803 776 bytes = 24,00 GiB = **25,77 GB decimais**) |
| Sistema | macOS 27.0.1 |
| Python / MLX / mlx-lm | 3.14.9 / 0.32.4 / **0.32.2** (`uv.lock`) |
| huggingface_hub / numpy | 2.2.0 / 2.5.4 |
| llama.cpp (K-quants) | v0.7.0 (620d222), binários em `experimentos/ferramentas/llama.cpp/build/bin` |
| Commit base do repositório | `acf5b9d`; tag congelada `protocolo-v1` |

**Convenção de unidades.** Todas as memórias neste estudo estão em **GB decimais (10⁹ bytes)**, que é o que `psutil`, `mx.get_peak_memory()` e o `time -l` devolvem divididos por 10⁹. Os "24 GB" da máquina são 24 GiB = 25,8 GB decimais. Tamanhos de modelo (`fp_gb`) e picos usam a mesma escala.

**Duas medidas de memória, que não são a mesma coisa.**
- *Pico do MLX* (`mx.get_peak_memory()`): máximo da memória **ativa** alocada pelo MLX (Metal). Não conta buffers liberados que ficaram no cache do MLX nem memória fora do MLX.
- *Footprint do processo* (`peak memory footprint` do `/usr/bin/time -l`): memória física do processo inteira, incluindo cache do MLX, Python, mapeamentos. É o que pressiona o sistema. Foi **0,6 a 2,3 GB maior** que o pico do MLX nos jobs medidos.

## 1. Pipeline original (22/10/2026), em uma página

1. `matriz.py` lê `matriz.json` (modelos × métodos × bits × sementes), gera a lista de *jobs*, aplica o guarda de memória e chama `rodar.py` por job.
2. `rodar.py` (um job = um modelo × método × largura):
   1. `quantizar()` gera o modelo em `experimentos/modelos/<ident>`: `mlx_lm convert` (fp e RTN), `mlx_lm gptq|awq|dwq` (métodos com calibração). Grava `tamanho_gb` e `tempo_quant_s` no CSV (status `quantizado`).
   2. `avaliar.py --fase qualidade`: perplexidade no WikiText-2 (janelas de 2048 tokens, uma por vez, NLL por janela salva em `resultados/nll/<ident>.npy`) e acurácia zero-shot em 5 tarefas (lm-eval). Grava no CSV (status `qualidade`).
   3. `avaliar.py --fase velocidade` (fase separada, máquina ociosa).
3. `analise.py` aplica os critérios do protocolo (H1–H4) com intervalos de confiança por *bootstrap* pareado sobre as janelas.
4. Chave de linha no CSV: `modelo, metodo, bits, grupo, seed`. `gravar()` atualiza a linha com a mesma chave sob trava de arquivo (`fcntl`).
5. `qualidade` Q = PPL_fp / PPL_q.

## 2. Alterações em arquivos já existentes

### 2.1 `experimentos/rodar.py` (+46 / −1 linhas; `git diff experimentos/rodar.py`)

| # | Alteração | Lógica | Motivo |
|---|---|---|---|
| R1 | `quantizar()` passa a executar o comando com `/usr/bin/time -l` via `Popen`, repassando o *stderr* ao log em tempo real e extraindo `peak memory footprint` | Imprime `[pico_quant] <metodo> <modelo> <bits>b: footprint X GB` no log do job; levanta `CalledProcessError` se o código de saída ≠ 0 | Medir o pico **real** de cada quantização em todo job futuro (validar a regra de memória fora da amostra) |
| R2 | Opção `--gptq-camada` (ou `EAQ_GPTQ_CAMADA=1`) | Para `gptq`, troca `python -m mlx_lm gptq …` por `gptq_camada.py … --hessiana bf16` | Quando a implementação padrão não cabe na RAM (§3.1) |
| R3 | Opção `--awq-liberar` (ou `EAQ_AWQ_LIBERAR=1`) | Para `awq`, troca `python -m mlx_lm awq …` por `awq_liberar.py …` | Remover a retenção de memória do AWQ padrão (§3.3) |
| R4 | Coluna extra `impl` no CSV | Preenchida com `gptq_camada.py (Hessiana bf16, identico ao mlx-lm)` ou `awq_liberar.py (gc por bloco, identico ao mlx-lm)` quando a implementação alternativa é usada | Rastrear qual implementação gerou cada linha. **Linhas anteriores a 25/10 não têm `impl`: usaram o `mlx_lm` padrão** |
| R5 | `import re, os` | — | Suporte às alterações acima |

- **R6 (26/10) Fase de velocidade protegida:** na fase `velocidade` o `rodar.py` só acrescenta `prefill_tps(_dp)`, `decode_tps(_dp)`, `pico_memoria_gb`, `data_velocidade` e `commit_velocidade`; **pula** (sem medir nem gravar) linhas com status `falhou*`; só promove `qualidade → completo`; não regrava `data`, `commit`, `impl`, `mlx_lm`, `mlx` nem `python`. Função nova `linha_atual()`. Motivo: o comportamento anterior desfazia a marca `falhou:invalido-nan` e perdia a rastreabilidade da linha de qualidade (caderno, Fase 17).

### 2.2 `experimentos/matriz.py` (+86 / −4 linhas; `git diff experimentos/matriz.py`)

| # | Alteração | Lógica | Motivo |
|---|---|---|---|
| M1 | `excluido(cfg, j)` e filtro em `jobs()` | Remove da lista os jobs cuja combinação `(modelo, metodo, bits)` casa com uma entrada de `excluir` em `matriz.json`; campos ausentes casam com qualquer valor | Falhas de ferramenta (GPTQ 3 bits, AWQ no SmolLM3) e limites de memória; evita repetir jobs que falham (o GPTQ 3 bits do SmolLM3 gastou 43 min até falhar) |
| M2 | `arq` repassado de `matriz.json` para cada job | Dimensões da arquitetura (§4.1) | Calcular a memória das Hessianas |
| M3 | Guarda de memória recalibrado (`estimativa_gb`, `necessario_sozinho_gb`, `pico_fp_rtn_gb`, `hessianas_gb`, `pico_gptq_awq_gb`, `usa_camada`, `pico_gptq_camada_gb`, `memoria_total_gb`) | Fórmulas na §4.2 | A estimativa antiga (`fp_gb × 1,5 + 4`) estava **alta demais para fp/rtn** (a fila ficou ~4,5 h parada esperando 14,1 GB livres num Mac com 12,6 GB, sendo que o pico medido do maior job era 10,5 GB) e **baixa demais para GPTQ e AWQ** (14,7 e 24,2 GB medidos contra 10,1 GB estimados no Qwen3-1,7B) |
| M4 | `comando()` acrescenta `--gptq-camada` quando `usa_camada(j)` e `--awq-liberar` para todo AWQ | A matriz escolhe sozinha a implementação alternativa | Sem isso, remover a exclusão do GPTQ do Qwen3-4B faria a matriz rodar a implementação padrão (estimativa de 57 GB) |
| M5 | Fase de velocidade: fila = qualidade válida (`acc_media` preenchida, status sem `falhou`) e modelo em disco; falha de velocidade grava `erro_velocidade` e **não toca o `status`** | Exclui os 5 jobs inválidos por NaN e os 8 sem qualidade (59 jobs); a falha de uma medida de velocidade não pode invalidar a linha de qualidade | Antes gravava `status = falhou:velocidade` na linha de qualidade válida |
| M6 | Fase de velocidade: limiar de memória para iniciar = peso do modelo (fp ou `fp_gb × (bits + 0,5)/16`) + 2,5 GB | A velocidade não carrega logits nem calibração; usar a regra da qualidade (12,8 GB para o Qwen3-4B fp) a travaria sem necessidade | Antes reutilizava `necessario_sozinho_gb` da qualidade |

### 2.3 `experimentos/matriz.json`

- **`arq`** por modelo: `d` (hidden), `i` (intermediária), `n` (camadas), `o_in` (entrada do `o_proj` = cabeças × dim. da cabeça). Lidos dos `config.json` do Hugging Face.
- **`excluir`** (estado em 25/10/2026, 17h): GPTQ 3 bits (todos os modelos); AWQ no SmolLM3; DWQ no Qwen3-4B; DWQ no Llama-3.2-3B. Histórico: entradas de GPTQ e AWQ do Qwen3-4B e AWQ do Llama foram **criadas em 25/10 e removidas** depois que o GPTQ camada a camada e o AWQ com liberação por bloco ficaram validados. Cópias anteriores em `resultados/backups/`.
- Cada entrada traz o `motivo` com a evidência.

### 2.4 `experimentos/analise.py` (+98 / −43 linhas; protocolo v2, seção 5)

- Cada dado tem **três estados**: presente e válido; **pendente** (ausente e fora de `excluir`: ainda pode chegar); permanentemente ausente (em `excluir`). Linhas com `status` iniciado por `falhou` não entram (inclui as invalidadas por NaN).
- `pendente(L, m, metodo, bits)`; `SEPARADOS = [SmolLM3-3B]` e `CONTADOS`: o SmolLM3 sai das contagens de H1 e H3 (caso à parte, decisão de 25/10).
- **H1:** "algum método ciente de dados" = os disponíveis em 4 bits por modelo (antes exigia os três). `rtn_ok` conta sempre; `nenhum` só é definitivo quando todos os métodos possíveis estão presentes. Veredito antecipado: `refutada` se `rtn_ok ≥ 3` ou `nenhum ≥ 3`; `corroborada` se `sucesso ≥ 4`; `aguardando dados` só se há dado pendente que poderia mudar o veredito; senão `inconclusiva`. **Limiares absolutos da v1 mantidos.**
- **H2:** células = RTN × {4, 3 bits} nos três Qwen3; GPTQ/AWQ/DWQ só em 0,6B e 1,7B ficam como suplementar.
- **H3:** 1ª metade (incrementos de L = 1 − Q do RTN, modelos com RTN completo); 2ª metade (melhor entre GPTQ e DWQ disponíveis em 3 bits contra o RTN, ≥ 20% de redução); contagem de "sem redução" ≥ 3 refuta cedo.
- **Jobs executados e inválidos** (status `falhou:invalido-*`, p.ex. GPTQ com NaN): registrados em `INVALIDOS` por `carregar()`; `pendente()` não os trata como pendentes (correção de 25/10, caderno E14). Sem isso a H1 ficava "aguardando dados" para sempre.
- **Sensibilidade:** `main()` calcula H1 e H3 também com o SmolLM3 contado e imprime/grava (`sensibilidade_com_caso_separado`).
- Saída JSON rotulada `protocolo-v2`.
- Original preservado em `resultados/backups/analise.py.protocolo-v1` (e no git, `HEAD`).

## 3. Ferramentas novas e a lógica de cada uma

**Critério de equivalência usado em todas as validações:** tensores idênticos bit a bit **e** NLL por janela idêntica contra a implementação padrão, em pelo menos dois modelos. É mais forte que comparar a perplexidade: com tensores idênticos, qualquer métrica derivada também é. Quando a alternativa **não** é idêntica (GPTQ em float32, DWQ com alvos truncados), usa-se a razão Q com IC 95% pareado e a regra escrita antes do teste (protocolo-v2, seção 7). O raciocínio por trás de cada escolha (e as alternativas descartadas) está em `metodologia/caderno-de-laboratorio.md`, seção 1A.

### 3.1 `gptq_camada.py` — GPTQ camada a camada

**Problema.** O `mlx_lm.quant.gptq` instala um acumulador de Hessiana (`Catcher`, `H += xᵀx`) em **todas** as camadas lineares, roda o modelo e só então quantiza. As Hessianas de todas as camadas ficam vivas ao mesmo tempo (acumuladores float32 + produtos bf16 do lote ≈ 1,5× o tamanho delas): 14,7 GB no Qwen3-1,7B.

**Algoritmo.**
```
semente = S; carregar modelo (preguiçoso); carregar calibração (todas as amostras, 512 tokens; lotes de 8)
acts = embedding(lotes)                         # ativações do modelo ORIGINAL
para cada camada i:
    envolver as nn.Linear da camada em Captura (acumula H = Σ xᵀx, igual ao Catcher)
    para cada lote h em acts: novas.append(camada(h))     # forward com pesos em precisão cheia
    para cada Linear: Hinv = inversa_da_hessiana(H); quantizar_linear(...)   # laço copiado do mlx-lm
    trocar as Linear pelas quantizadas; liberar H
    acts = novas                                 # a próxima camada recebe ativações do modelo ORIGINAL
(lm_head amarrado: não há) ; embedding → a 6 bits (reserva); salvar como o mlx-lm
```
**Por que é o mesmo método.** No `mlx_lm`, todas as Hessianas vêm de **uma única passada no modelo original**; aqui cada camada recebe as ativações do modelo original (não as do quantizado). Os acumuladores, o amortecimento (1% da média da diagonal), a fatoração, o laço de atualização de pesos e o empacotamento (`quantize` importado do `mlx_lm`) são os mesmos; a semente é fixada na mesma ordem (semente → carga do modelo → dados), então as amostras e os lotes coincidem.

**Modos.** `--hessiana bf16` (padrão do mlx-lm; produto `xᵀx` em bf16 somado em float32) e `--hessiana fp32` (produto em float32; **desvio**, §3.2).

**Validação (Qwen3, 4 bits, grupo 64, semente 0, `bf16`) contra `mlx_lm gptq`:**

| | 0,6B | 1,7B |
|---|---|---|
| Tensores idênticos | 704 / 704 | 704 / 704 |
| `config.quantization` | idêntica | — |
| max\|ΔNLL por janela\| (146 janelas) | 0 | 0 |
| PPL | 22,9027 = 22,9027 | 18,1849 = 18,1849 |
| Pico do MLX (padrão → camada a camada) | 5,8 → 1,44 GB | 14,7 → 3,31 GB |
| Footprint (camada a camada) | 2,54 GB | 6,87 GB |
| Tempo | 112 → 123 s | 310 → 466 s (466 s com concorrência de outro job) |

**Modo `fp32` não reproduz o padrão:** no 0,6B, PPL 22,58 contra 22,90; razão Q_novo/Q_padrão = 1,0143 (IC 95% pareado 1,0127–1,0159, **não contém 1**). Portanto o GPTQ em float32 é **diagnóstico**, não substitui o padrão (protocolo-v2, seção 7, A).

**Limites.** Não suporta janela deslizante (asserção). Equivalência verificada em dois Qwen3; nos demais modelos o modo `bf16` reproduz também as **falhas** do padrão (NaN). Footprint no Qwen3-4B: 17,9 GB (previsto 17,5).

### 3.2 `testar_hessiana.py` — por que o GPTQ dá NaN

**Hipótese (originada da leitura do `gptq.py`):** o `Catcher` acumula `xᵀx` em bf16; em matrizes quase singulares o arredondamento pode torná-las indefinidas, o Cholesky devolve NaN e o NaN se propaga às colunas seguintes.

**Método.** Percorre o modelo camada a camada (CPU opcional, `--cpu`), coleta a Hessiana de `q_proj` (= k, v), `o_proj`, `gate_proj` (= up) e `down_proj` em duas versões — `H_orig` (como o mlx-lm: produto bf16) e `H_exata` (float32) —, repete `compute_inverse_hessian` (amortecimento de 1%, Cholesky, inversa, Cholesky superior) e conta NaN. Para matrizes ≤ 4096 calcula o menor autovalor (`eigvalsh`).

**Resultados (todas as camadas de cada modelo).**

| Modelo | Matrizes que falham com `H_orig` (bf16) | Com `H_exata` (fp32) |
|---|---|---|
| SmolLM3-3B | `o_proj` 0, 5, 34; `down_proj` 10 | nenhuma |
| Llama-3.2-3B | `o_proj` 0 | nenhuma |
| Qwen3-4B | `o_proj` 0, 1, 24, 26, 30; `down_proj` 6, 35 | nenhuma |

Exemplos de menor autovalor da `H_orig`: Llama `o_proj` 0 = −2,42 (amortecimento 0,41); Qwen3-4B `o_proj` 30 = −403 (254); SmolLM3 `o_proj` 34 = −103 (25,5). **Não é mau condicionamento** (razão diagonal/amortecimento de 10³–10⁴ em todas as camadas, inclusive nas saudáveis). Não foi investigado por que só essas matrizes são quase singulares.

### 3.3 `perfil_awq.py` e `awq_liberar.py` — AWQ sem retenção de memória

**Problema.** AWQ padrão: 13,4 GB (0,6B) e 24,2 GB (1,7B) de pico do MLX.

**Diagnóstico (`perfil_awq.py`).** Envolve `run_layer`, `search_best_scale`, `search_best_clip`, `apply_scale`, `scale_block` e `clip_block` e imprime memória ativa, pico acumulado e cache a cada chamada, **sem alterar nenhum cálculo**. No 0,6B: a memória ativa ao fim de cada bloco **cresce ~1,4 GB por bloco** e despenca no fim. O tamanho das entradas guardadas por bloco (`input_feat`: 65 536 tokens × 2 B × (3·1024 + 2048 + 2·1024 + 3072) = 1,34 GB) coincide com esse crescimento. Leitura do `awq.py`: `Catcher` atribui `module.input_feat` e nunca o apaga.

**Correção (`awq_liberar.py`).** (a) `mx.clear_cache()` — que o `awq.py` já chama ao fim de cada bloco — passa a ser precedido de `gc.collect()`; (b) `mx.set_cache_limit(1 GB)` (o cache chegou a 11,5 GB e conta no footprint). Nenhuma delas altera valores.

**Mecanismo — o que está provado e o que não está.** Provado empiricamente: com a correção a memória ativa fica **plana** entre blocos (2,70 → 2,94 GB em 28 blocos, +0,01 GB/bloco) e o resultado é bit a bit idêntico. **Não** foi identificado qual referência exata mantinha as entradas vivas; a hipótese é coleta de lixo cíclica atrasada de grafos de módulos (o perfil original mostra quedas periódicas de memória, típicas de coletas).

**Validação contra `mlx_lm awq` (4 bits, grupo 64, semente 0):**

| | 0,6B | 1,7B |
|---|---|---|
| Tensores idênticos | 704 / 704 | 704 / 704 |
| max\|ΔNLL por janela\| | 0 | 0 |
| PPL | 23,7196 = 23,7196 | 17,2334 = 17,2334 |
| Pico do MLX (padrão → liberado) | 13,42 → 4,17 GB | 24,2 → 8,44 GB |
| Footprint (liberado) | 5,43 GB | 9,30 GB |
| Tempo | 112 → 109 s | 445 → 325 s |

**Ruído entre sementes do AWQ (4 bits):** PPL 23,72 / 23,62 / 23,96 (0,6B; desvio 0,18 = 0,8%) e 17,23 / 17,12 / 17,34 (1,7B; 0,11 = 0,7%).

### 3.4 `dwq_sublote.py` — DWQ com alvos do professor em sub-lotes

**Problema.** No DWQ, o professor em precisão cheia e o aluno ficam na memória, com logits completos por passo. `--target-dir` pré-calcula os alvos do professor e dispensa o professor no treino, **mas** os alvos guardam só os **1024 maiores logits** (`argpartition`) — a perda é truncada, então o resultado **não é idêntico** ao DWQ padrão (logits completos) — e o cálculo dos alvos consome memória ∝ lote × tokens × vocabulário (12,4 GB de MLX e 14–20 GB de footprint já no 0,6B).

**Lógica.** Substitui `compute_dwq_targets` por uma versão que processa **uma amostra por vez**, concatena os resultados e grava **um arquivo por lote** (a indexação que o treino exige). Linhas são independentes ⇒ mesmos alvos a menos de ruído numérico.

**Verificação (CPU, lote aleatório 4 × 256, Qwen3-0,6B):** 100% dos índices iguais (como conjuntos por posição) e diferença máxima 0 nos logits ordenados. **Não verificado na GPU** (lotes e linhas podem diferir por arredondamento de bf16).

**Resultado do diagnóstico real (0,6B, 4 bits, máquina livre, 25/10 16:18):** fase de alvos concluída (6,6 GB em disco); treino chegou a ~400 dos 512 passos (perda estável, ~2 850 tokens/s) com pico do MLX de **5,89 GB**, mas **footprint de 20,05 GB** — a trava de segurança (1,5 GB livres) abortou antes de salvar. **Sem comparação de qualidade ainda.** O hiato 5,9 → 20 GB sugere cache do MLX e retenção do Python (hipótese não testada).

### 3.5 `medir_pico_quant.py` — medição de pico de memória

Roda uma quantização num processo próprio, no mesmo comando do `rodar.quantizar` (`runpy` do módulo `mlx_lm`), com: pico do MLX (`mx.get_peak_memory`), amostragem a cada 0,5 s da memória disponível do sistema e do swap (`psutil`), **trava de segurança** (encerra o processo se a memória disponível cair abaixo de `--piso-gb`) e footprint via `/usr/bin/time -l`. Saídas: `resultados/pico-quantizacao.csv` (MLX) e `resultados/pico-footprint.csv` (footprint). Opções `--saida` (mantém o modelo) e `--extra` (argumentos extras da ferramenta, p.ex. `--target-dir`; o caminho **não pode ter espaços**).

**Medições (4 bits, grupo 64):**

| Modelo | Método | Pico MLX | Footprint | Observação |
|---|---|---|---|---|
| Qwen3-0,6B | GPTQ | 5,80 | 8,12 | 112 s |
| Qwen3-0,6B | AWQ | 13,42 | 15,58 | swap +1,9 GB |
| Qwen3-0,6B | DWQ | > 6,14 | — | abortado pela trava (3 GB) |
| Qwen3-1,7B | GPTQ | 14,66 | — | swap +3,8 GB; 310 s |
| Qwen3-1,7B | AWQ | 24,20 | — | swap +7,6 GB; 445 s |
| Qwen3-1,7B | DWQ | > 9,56 | — | abortado pela trava (1,5 GB) |
| Llama-3.2-3B | GPTQ (padrão) | — | 26,06 | 2 522 s |
| Qwen3-4B | GPTQ (camada a camada) | — | 17,90 | 930 s |
| 0,6B / 1,7B | fp (convert) | 1,19 / 3,44 | 1,83 / 4,07 | conversão |
| 0,6B / 1,7B | rtn (convert) | 1,53 / 2,27 | 2,20 / 3,83 | conversão |
| Qwen3-0,6B | DWQ `--target-dir` (fase de alvos) | 12,42 | 14,13 → 19,83 | abortado em 12 e 16 s (a 2ª, sozinha) |

### 3.6 `comparar_gptq.py` — comparação de modelos quantizados

Compara dois diretórios de modelo tensor a tensor (pesos empacotados `uint32`, escalas e *biases*) e, opcionalmente, a NLL por janela do WikiText-2 do modelo novo contra o `.npy` do padrão, com a razão Q_novo/Q_padrão e IC 95% por *bootstrap* pareado (10 000 reamostragens). Usado em todas as validações de equivalência acima.

### 3.8 `kquant_velocidade.py`, `rodar_velocidade.sh`, `resumo_contaminacao.py` — fase de velocidade

- **`kquant_velocidade.py`:** `llama-bench -m <GGUF> -p 512 -n 128 -r 5 -ngl 99 -o csv` para cada modelo × tipo (F16, Q8_0, Q4_K_M, Q3_K_M, Q2_K), os mesmos parâmetros do MLX (`avaliar.velocidade`: prompt de 512, 128 gerados, 5 repetições após aquecimento). Grava `resultados/kquant-velocidade.csv` (retomável). Verificado em um GGUF (Qwen3-0,6B Q8_0: prefill 13 453 ± 30 e decode 276,9 ± 0,5 tok/s).
- **`rodar_velocidade.sh`:** backup do `resultados.csv` → espera → **pré-voo** (nenhum job pesado, ≥ 14 GB livres, carga < 2 por 2 min; registra no log apps abertos, memória, swap e bateria) → **controle antes** (Qwen3-0,6B RTN 4 bits × 3, sem gravar) → amostragem de CPU do app Claude e do sistema a cada 30 s → `matriz.py --fase velocidade` → `kquant_velocidade.py` → **controle depois** → `resumo_contaminacao.py` → **checagem de integridade** (compara com o backup as colunas de qualidade, `data`, `commit`, `impl` e os `status` de falha; registra `[INTEGRIDADE] OK/FALHOU`).
- **`resumo_contaminacao.py`:** média e máximo do CPU do app Claude e do sistema nas amostras; deriva e CV do decode do controle antes e depois. **Limite:** a contaminação pelo app aberto é medida, não eliminada; a atribuição a cada job é aproximada (amostras de 30 s).
- **Verificação em cópia do CSV (26/10):** `rodar.py` na fase de velocidade: linha de qualidade → `completo` com decode 404,8 tok/s, prefill 14 143 tok/s, tudo de qualidade intacto, 0 outras linhas alteradas; GPTQ inválido do SmolLM3 → pulado; fila simulada com 59 jobs e 0 inválidos.

### 3.7 `analise_h3_nll.py` — análise secundária (pós-hoc) da H3

`D_b = média das janelas de (NLL_q,b − NLL_fp) = ln(PPL_q / PPL_fp)` em nats por token; `S = (D₂ − D₃) − (D₃ − D₄)`; superlinear se o IC 95% de S > 0. Motivo: Q satura em 0 aos 2 bits, e o incremento de 3→2 bits de L = 1 − Q tem **teto** igual ao Q de 3 bits. Também reproduz o critério original e a 2ª metade da H3. Não substitui o veredito original. Resultado parcial em `resultados/h3_nll.md`.

## 4. Fórmulas do guarda de memória (estado em 25/10/2026)

### 4.1 Dimensões (`matriz.json`)

| Modelo | `fp_gb` | d | i | n | o_in |
|---|---|---|---|---|---|
| Qwen3-0,6B | 1,2 | 1024 | 3072 | 28 | 2048 |
| Qwen3-1,7B | 4,1 | 2048 | 6144 | 28 | 2048 |
| SmolLM3-3B | 6,2 | 2048 | 11008 | 36 | 2048 |
| Llama-3.2-3B | 6,4 | 3072 | 8192 | 28 | 3072 |
| Qwen3-4B | 8,1 | 2560 | 9728 | 36 | 4096 |

### 4.2 Fórmulas

- **fp / rtn:** `pico = max(fp_gb + 0,5; tamanho + 2,7)`, com `tamanho = fp_gb` (fp) ou `fp_gb × (bits + 0,5)/16` (rtn). Base: 24 linhas medidas — pico da perplexidade = tamanho do modelo + 1,9 a 2,7 GB; conversão ≤ tamanho bf16 (0,6B e 1,7B). `estimativa = pico + 1,5`; `inicia com pico + 2`.
- **GPTQ padrão:** `pesos + 1,5 × H + 1,5 GB` (MLX), com `H = 4 × n × (5d² + o_in² + i²)/10⁹`; footprint = MLX × 1,4. Ajustado em 0,6B e 1,7B. **Extrapolação a modelos grandes superestima** (Llama: previsto 40,2 GB, medido 26,06 GB).
- **GPTQ camada a camada** (`usa_camada`: pico padrão > RAM): `2,1 × fp_gb + 0,5` (previsto 17,5 GB no Qwen3-4B; medido 17,90).
- **AWQ** (sempre `awq_liberar`): `footprint = −1,13 + 3,66 × input_feat + 0,40 × bits + 0,4 GB`, com `input_feat = 128 × 512 × 2 B × (3d + o_in + 2d + i)` (entradas guardadas de um bloco, em GB). Ajustada em 10 medições (Qwen3-0,6B e 1,7B a 4 bits; Llama-3.2-3B e Qwen3-4B a 2, 3, 4 e 8 bits); resíduo máximo 0,23 GB; margem 0,4 GB; folga mínima 0,14 GB. Footprints medidos (GB): 5,43 · 9,30 · Llama 12,70 / 12,99 / 13,37 / 14,81 · Qwen3-4B 12,27 / 12,74 / 13,18 / 14,99. Histórico: `4,0 + 1,4 × fp_gb` subestimou o Llama a 4 bits (25/10); `0,5 + 3,66 × input_feat` (sem bits) subestimou os de 8 bits em 1,2–1,4 GB (26/10). Só dois modelos medidos em várias larguras: a validar com um modelo novo.
- **DWQ: não calibrado** (só limites inferiores): mantém `fp_gb × 3 + 4`.
- **Limiar de partida** (GPTQ/AWQ): `min(estimativa + 2; 0,5 × RAM total)` (12,9 GB). Jobs maiores que a RAM rodam sozinhos com swap (SmolLM3 GPTQ, AWQ 1,7B), sem travar.

## 5. Scripts de automação e vigilância

| Script | Função |
|---|---|
| `executar_etapa4.sh` (existente) | Pipeline completo (qualidade → K-quants → velocidade → análise), retomável |
| `agendar_llama_gptq.sh`, `agendar_qwen4b_gptq.sh`, `agendar_awq_grandes.sh` | Rodam um job específico, em série e sozinhos; ao fim conferem a perplexidade (`[conferencia]`: detectam NaN) |
| `continuar_lista.sh` | Réplicas de AWQ e K-quants; **não** inicia a velocidade |
| `testar_dwq_alvos.sh`, `rodar_diagnosticos.sh` | Testes/diagnósticos DWQ (alvos) e perfil do AWQ, sozinhos |
| `vigiar_espera.sh` | Sai com `STALL:` se a fila ficar > 1 h esperando memória (ou viva, sem job e sem escrita no log); o assistente é acordado e envia e-mail |
| `repetir_fp_0.6B.sh` | Repetição do tempo do Qwen3-0,6B fp (8 h 53 min na 1ª rodada); **não está agendado hoje** |

## 6. Integridade dos dados

- **Linhas inválidas** (status `falhou:invalido-nan`, coluna `obs`, métricas originais preservadas, ignoradas por `analise.py`): GPTQ 4 bits do Llama-3.2-3B e do Qwen3-4B; GPTQ 8/4/2 bits do SmolLM3. Todas com PPL = NaN e acurácia média 0,3438 (nível do acaso).
- **Linhas de falha por ferramenta** (`falhou:qualidade`): GPTQ 3 bits (todos), AWQ do SmolLM3. As do Llama (erro 401, modelo restrito antes da aprovação da Meta) foram sobrescritas ao rodar.
- **Backups** com checksum SHA-256 em `resultados/backups/`.
- O `resultados.csv`, as NLL por janela (`resultados/nll/`), as medições de memória e os backups entram no git a partir de 25/10/2026; as logs (`experimentos/logs/`) e os modelos continuam fora (`.gitignore`).

## 7. Pendências, riscos e o que não está validado

1. DWQ (alvos em sub-lotes): treino e salvamento não concluídos; sem comparação de qualidade contra o padrão.
2. Extrapolações de memória a 3B e 4B (AWQ liberado, GPTQ camada a camada de outros modelos): a validar com os `[pico_quant]` dos jobs em andamento (AWQ do Llama e do Qwen3-4B).
3. Equivalência de `gptq_camada.py` e `awq_liberar.py` com o `mlx_lm` demonstrada em Qwen3-0,6B e 1,7B; nos modelos Llama e Qwen3-4B deve ser conferida (re-executar a comparação com a implementação padrão onde couber).
4. Origem exata da retenção de memória do AWQ não identificada.
5. Por que só poucas matrizes são quase singulares no GPTQ: não investigado.
6. A fase de velocidade (H4) não foi iniciada; K-quants concluídos para os cinco modelos.
7. ~~`protocolo-v2` rascunho; `protocolo.md` modificado~~ — resolvido em 25/10: v2 vigente (tag `protocolo-v2`), `protocolo.md` idêntico à tag `protocolo-v1`, `analise.py` aplicando a v2.

## 8. Checksums SHA-256 do código e do protocolo no commit de 26/10/2026 10:40 (12 primeiros caracteres)

Os documentos (caderno, processo, READMEs, este arquivo) não entram porque mudam a cada atualização; para eles vale o histórico do git. Compare com `shasum -a 256 <arquivo>`. Versões anteriores de `analise.py` e `matriz.py` estão em `resultados/backups/`.

| Arquivo | Linhas | SHA-256 |
|---|---|---|
| `experimentos/gptq_camada.py` | 203 | `fa692a912ff8` |
| `experimentos/awq_liberar.py` | 68 | `83ef7dccd472` |
| `experimentos/dwq_sublote.py` | 116 | `d6084a3aecb6` |
| `experimentos/testar_hessiana.py` | 147 | `4cccee44647c` |
| `experimentos/medir_pico_quant.py` | 134 | `652ad7440d90` |
| `experimentos/perfil_awq.py` | 71 | `44c325ae0176` |
| `experimentos/comparar_gptq.py` | 62 | `01d1c97ae066` |
| `experimentos/analise_h3_nll.py` | 147 | `54bd8aa132f5` |
| `experimentos/analise.py` | 233 | `8ede24fecad3` |
| `experimentos/matriz.py` | 236 | `69bc98ebef76` |
| `experimentos/rodar.py` | 226 | `9ae89a953765` |
| `experimentos/matriz.json` | 98 | `b87866b9f463` |
| `experimentos/kquant_velocidade.py` | 80 | `4cb2e79614d8` |
| `experimentos/resumo_contaminacao.py` | 36 | `e1b5cff664d2` |
| `experimentos/rodar_velocidade.sh` | 100 | `e42fe78b8a2c` |
| `experimentos/vigiar_espera.sh` | 41 | `e63eacee9573` |
| `experimentos/agendar_awq_restantes.sh` | 33 | `46461e07dec4` |
| `experimentos/continuar_lista.sh` | 22 | `fd4ac6263d7c` |
| `experimentos/rodar_diagnosticos.sh` | 40 | `b471a0aca0e7` |
| `metodologia/protocolo.md` | 44 | `642834289f36` |
| `metodologia/protocolo-v2.md` | 123 | `df093ffbfa54` |

Backups (`experimentos/resultados/backups/`):

- `analise.py.antes-da-correcao-invalidos` — `2430b3c82212`
- `analise.py.protocolo-v1` — `7245741450eb`
- `matriz.json.antes-das-dimensoes-de-arquitetura` — `3166ac2897f2`
- `matriz.json.antes-de-reabilitar-awq-llama` — `e41248fe20eb`
- `matriz.py.antes-da-formula-awq-v2` — `2027cef07d83`
- `matriz.py.antes-da-formula-awq-v3` — `e8c7c464122c`
- `resultados.csv.antes-da-velocidade-20261026-1039` — `c42cf9ed23f1`
- `resultados.csv.antes-de-invalidar-gptq-llama-qwen4b` — `f7a976b37047`
- `resultados.csv.antes-de-invalidar-gptq-smollm3` — `4670be8bab76`
- `resultados.csv.em-25-10-17h` — `7a2c36b5344f`

## 9. Protocolo v3: alterações para a extensão pré-registrada (26/10/2026, noite)

Motivo e regras: `metodologia/protocolo-v3.md`. Nada da v2 foi alterado nos dados nem nas regras; as mudanças só acrescentam.

- **`gptq_camada.py`:** nova função `empacotar(w, bits, scales, biases)`.
  - Os inteiros são os mesmos do `quantize` do mlx-lm. O empacotamento é um fluxo contíguo de bits em palavras uint32 (o elemento i ocupa os bits [i·b, (i+1)·b)), que é o formato do `mx.quantize` e vale também para 3 e 6 bits.
  - 2, 4 e 8 bits continuam usando o `quantize` do mlx-lm (caminho validado na v2); 3 bits usa `empacotar()`.
  - **Validação (`testes_v3.py`):** com inteiros sem arredondamento, os bits são idênticos aos do `mx.quantize` em 2, 3, 4, 6 e 8 bits. Com valores reais, o resultado é idêntico ao mlx-lm em 2, 4 e 8 bits e difere do `mx.quantize` só em empates de arredondamento (≤ 0,002% das palavras).
- **`rodar.py`:** método `gptq_fp32`, que chama `gptq_camada.py --hessiana fp32` em qualquer largura com `impl` = "gptq_camada.py (Hessiana fp32, v3)". Ele tem nome próprio no CSV para não sobrescrever as linhas do GPTQ padrão.
- **`matriz.py`:**
  - `--config` (padrão `matriz.json`; a v3 usa `matriz-v3.json`).
  - Grades por bloco (`jobs_grades`).
  - `--ate 'AAAA-MM-DD HH:MM'`: nenhum job novo começa depois desse horário.
  - Estimativa do `gptq_fp32` = a do `gptq_camada` + 1 GB, **não calibrada**. Ela é conferida com o `[pico_quant]` do primeiro job.
- **`matriz-v3.json`:** 52 jobs, em seis blocos:
  1. GPTQ-fp32 a 4 e 3 bits nos 5 modelos da v2 (o Qwen3-0,6B primeiro, como validação);
  2. Qwen2.5-0.5B;
  3. Llama-3.2-1B;
  4. Qwen2.5-1.5B;
  5. Qwen2.5-3B;
  6. réplicas de AWQ.
  - Dimensões lidas dos `config.json`: Qwen2.5-0.5B (d 896, i 4864, n 24), 1.5B (1536, 8960, 28) e 3B (2048, 11008, 36). Os três sem janela deslizante e com embedding amarrado.
  - O Llama-3.2-1B usa as dimensões do model card, a conferir depois do download (acesso pendente).
- **`analise_v3.py`:** regras da seção 3 da v3, com saída em `hipoteses-v3.json`.
  - As regras de decisão são funções puras, testadas em `testes_v3.py` (23 casos, incluindo cenários de ponta a ponta com NLL sintética).
  - Usa a mesma matriz de reamostragem para todo vetor com o mesmo número de janelas, o que pareia métodos e tamanhos da família.
- **`rodar_fim_de_semana.sh`** (job semanal `com.edgeai.v3-fds`, sexta 18:00):
  - roda só na janela de sexta 18h a segunda 22h;
  - faz a validação uma única vez;
  - só põe na fila modelos já baixados;
  - roda o `conferir_nan.py`;
  - confere a integridade das linhas que já existiam;
  - remove o próprio agendamento quando a grade termina.

Checksums no commit da tag `protocolo-v3`:

| Arquivo | Linhas | SHA-256 |
|---|---|---|
| `experimentos/gptq_camada.py` | 221 | `ce4846206179` |
| `experimentos/rodar.py` | 234 | `ac50b2973419` |
| `experimentos/matriz.py` | 273 | `c8cb4809b0e0` |
| `experimentos/matriz-v3.json` | 332 | `d4b6ff5a2803` |
| `experimentos/analise_v3.py` | 236 | `b46dcdaf1f01` |
| `experimentos/testes_v3.py` | 124 | `c3c850961f71` |
| `experimentos/rodar_fim_de_semana.sh` | 116 | `9d704c0b0b43` |
| `experimentos/conferir_nan.py` | 27 | `bdc0a2a42927` |
| `experimentos/avaliar.py` | 145 | `f781996f9a85` |
| `metodologia/protocolo-v3.md` | 140 | `dc67133d9443` |

## 10. Protocolo v4, etapa 8: método próprio SGQ (19–22/11/2026)

Regras: `metodologia/protocolo-v4.md` (tag `protocolo-v4`), adendos `protocolo-v4.1.md` (bits {2,3,4}, porque com {3,4} o orçamento B3 só admitia o GPTQ-fp32 uniforme) e `protocolo-v4.2.md`. Plano de desenvolvimento em `metodologia/sgq-desenvolvimento.md`. Cronologia nas Fases 27–34 do caderno.

- **`sgq.py`:** quantização guiada por sensibilidade, em três passos.
  1. **Sensibilidade:** para cada projeção dos blocos (q, k, v, o, gate, up, down) e cada largura permitida, mede o aumento de NLL quando *só* essa projeção é quantizada por RTN. A passada recomeça no bloco da projeção, com as ativações do original em cache. Usa as amostras de calibração, nunca o WikiText-2. Há um cache em disco (`--sens-cache`).
  2. **Alocação:** distribui os bits por projeção minimizando a soma das sensibilidades sob um orçamento de bytes. O algoritmo é guloso pela redução de perda por byte sobre o fecho convexo de cada projeção, e o custo inclui escalas e vieses (`bits + 32/grupo` por peso). B3 tem o tamanho do GPTQ-fp32 de 3 bits; B35 corresponde a 3,5 bits nominais.
  3. **Quantização:** a mesma do `gptq_camada.py --hessiana fp32`, com os bits de cada projeção, gravados na config por módulo, que o mlx-lm lê. Com `--uniforme N` todas as projeções recebem N bits.
  - **Regressão:** `--uniforme 3` e `--uniforme 4` no Qwen3-0,6B deram 704/704 tensores idênticos ao GPTQ-fp32. O B3 misto ficou com o mesmo tamanho em disco que o GPTQ-fp32 de 3 bits, com 16 B de diferença no cabeçalho.
- **`sgq_dev.py`, `sgq_teste.py`, `analise_sgq_teste.py`, `executar_sgq_teste.sh`:** o desenvolvimento roda só nos Qwen3-0,6B e 1,7B. O teste congelado (tag `sgq-congelado`) roda só no Llama-3.2-3B, no Qwen3-4B e no SmolLM3-3B, com hiperparâmetros fixos. As funções `boot_q` e `boot_delta` (bootstrap pareado, 10 000 reamostragens, semente 0) são reaproveitadas por todas as análises seguintes.
- **Resultado:** **H5 refutada** (B3 pior que o GPTQ-fp32 no Qwen3-4B e no SmolLM3-3B; o Llama-3.2-3B ficou indeterminado, com os dois colapsados). **H6 refutada** (o SGQ custa 2,3–2,4× o tempo do GPTQ-fp32, contra o limite de 1,5×).
- **Causa provável:** a sensibilidade medida por RTN, uma projeção por vez, subestima o custo dos 2 bits sob a compensação de erro do GPTQ e ignora a interação entre projeções.

## 11. Etapa 9: quantização e avaliação por streaming (22/11/2026)

Objetivo: modelos cujo bf16 (65–145 GB) não cabe nos 24 GB. Cronologia nas Fases 35–36.

- **`gptq_stream.py`:** a mesma quantização de `gptq_camada.py`, porque importa `Captura`, `quantizar_bloco`, `empacotar` e `fazer_erro`. O que muda é a escrita: cada bloco quantizado vai para `model-LNNNNN.safetensors` e é descartado. Embedding (6 bits, grupo 64), norma final e `lm_head` vão para `model-extras.safetensors`, e o `config.json` sai no formato do mlx-lm. Os pesos do original são lidos preguiçosamente (`load(lazy=True)`).
  - `--retomar` reaproveita as camadas já gravadas. No modo sequencial, ele passa adiante a saída do bloco *quantizado* salvo. Interromper e retomar dá 704/704 tensores idênticos.
  - `--max-camadas N` é um ensaio de memória que não salva o modelo.
- **`avaliar_stream.py`:** NLL por janela, passando todas as janelas por uma camada de cada vez. Cada camada é lida do disco uma vez e descartada. As janelas são as de `avaliar.nll_por_janela` (blocos de 2048 tokens do teste do WikiText-2, em ordem), e `--janelas 48` usa as 48 primeiras. O caminho é o mesmo para bf16 e quantizado.
- **Validação (`testes_v4b.py`):** no Qwen3-0,6B, o `gptq_stream` gerou 704/704 tensores idênticos aos do `gptq_camada.py`. O streaming reproduziu a NLL por janela salva, com diferença máxima 0, no bf16 e no quantizado. No Qwen3-4B bf16, a NLL também foi idêntica (PPL 13,66068).
- **Etapa 9a (Qwen2.5-32B, GPTQ-fp32 3 bits):** Q = 0,773 (IC95% 0,729–0,813), com pico de 17,56 GB. Reprovou no portão de memória de 16 GB, o que motivou o adendo v4.3.

## 12. Protocolo v4.3: GPTQ+ e as emendas de memória (22–23/11/2026)

Regras: `metodologia/protocolo-v4.3.md` (tags `protocolo-v4.3`, `v4.3.1`, `v4.3.2`, `v4.3.3`). O adendo foi escrito antes de qualquer execução do GPTQ+, e cada emenda antes de qualquer resultado que ela pudesse afetar. Cronologia nas Fases 37–43.

### 12.1 O método (`gptq_camada.py`; opções desligadas por padrão)
- **`--sequencial`:** depois de quantizar o bloco, roda o bloco *quantizado* sobre as ativações, e essa saída calibra o bloco seguinte. Antes, cada bloco era calibrado com as ativações do modelo original, como no mlx-lm.
- **`--act-order` (`quantizar_linear_act_order`):** as colunas são processadas por `diag(H)` decrescente, com a Hessiana e a inversa permutadas. Os **grupos são estáticos**, como em `static_groups` do AutoGPTQ: escalas e vieses saem de W original na ordem natural, para manter o formato de grupos contíguos do `mx.quantize`. Cada coluna usa a escala do seu grupo original, e no fim W é despermutado.
- **Sem mudar a matemática:**
  - **Hessiana compartilhada:** uma `Captura` por entrada distinta (q/k/v têm a mesma entrada, e gate/up também).
  - **Inversa passo a passo:** em `inversa_da_hessiana`, cada intermediário é avaliado e solto. Matrizes de lado ≥ 16 384 vão para o disco durante a Cholesky, com no máximo 2 matrizes vivas.
  - **Cache do MLX:** 3 GB só no laço das colunas e 0,5 GB fora dele.
  - **Regressão:** com as opções desligadas, `testes_v4.py` e `testes_v4b.py` deram 704/704 tensores idênticos e NLL idêntica.
- **Escolha pré-declarada:** `gptq_mais.py`, `analise_gptq_mais.py` e `executar_gptq_mais_{dev,teste}.sh`, com resultados em `resultados/gptq-mais/`. Nos Qwen3-0,6B/1,7B, venceu o **seqact** (ΔNLL médio −0,247 contra a base). Exemplo: no Qwen3-1,7B, Q passou de 0,544 para 0,834, com custo de ~+5% de tempo.
- **H8 (modelos de teste, 3 bits): corroborada em 3/3.**
  - Llama-3.2-3B: 0,632 contra 0,006 (o GPTQ-fp32 colapsava).
  - Qwen3-4B: 0,888 contra 0,875.
  - SmolLM3-3B: 0,852 contra 0,831.
  - Família Qwen2.5: 1,5B 0,812 contra 0,470; 3B 0,838 contra 0,810.
  - O portão escolheu o GPTQ+ para o 72B.

### 12.2 Emendas (só robustez e memória; resultados idênticos)
- **v4.3.1 — amortecimento de reserva:** se a inversa sair com NaN (Cholesky em fp32 de Hessiana mal condicionada, visto na `down_proj` da camada 2 do Qwen2.5-1,5B com seqact), ela é repetida com amortecimento de 0,1 e depois 1,0. Sem NaN, o resultado é o de antes. No 72B seqact, só foi usado nas camadas 78 (0,1) e 79 (1,0); na base, nunca.
- **Memória do 72B (Fase 39):**
  - embedding e `lm_head` (2,5 GB cada) soltos no início e relidos do disco só no fim;
  - Hessiana e peso original soltos logo depois do uso;
  - no modo sequencial, a saída da passada de calibração não é guardada.
- **v4.3.2 — `lm_head` em blocos de linhas** (`gptq_stream.quantizar_linear_em_linhas`, 16 384 linhas):
  - Hinv e a permutação são calculadas uma vez e aplicadas a cada bloco, e os pedaços são concatenados no eixo 0.
  - O resultado não muda porque no GPTQ cada linha de saída é quantizada de forma independente: o erro corre entre colunas da mesma linha, e os grupos correm ao longo das colunas.
  - **`testes_v4c.py`:** 12/12 casos bit a bit idênticos à matriz inteira, em 3 formas (com último bloco incompleto), com e sem act-order, a 3 e 4 bits. Sem act-order, `inversa_da_hessiana` amortece H no lugar, então o teste passa cópias.
  - Motivo: o `lm_head` inteiro (152 064 × 8 192) gerava um intermediário de ~15 GB.
- **v4.3.3 — base por streaming:** com `quantizar_bloco(..., despejar=True)`, só no `gptq_stream` e só sem o modo sequencial:
  - as saídas do bloco original vão para safetensors temporários durante a quantização e voltam no fim;
  - as entradas do bloco são soltas depois da calibração;
  - a trava da base do 72B passou de 2,5 para 1,5 GB livres (`executar_72b.sh`, função `piso`), por causa de quedas breves na troca de camada (mínimo medido de 2,18 GB).
  - `testes_v4b.py`: 704/704 tensores e NLL idênticos.
- **Trava de memória (`G.vigiar`):** uma thread checa a memória disponível (psutil) a cada 0,5 s e aborta o processo abaixo do piso. A fila (`executar_72b.sh`) tenta de novo com `--retomar`.

### 12.3 Resultado no Qwen2.5-72B (3 bits, grupo 64 = 3,5 bits/peso, ~30 GB; 48 janelas; `resultados/etapa9/veredito-72b.md`)
| Método | PPL | Q (IC95%) | Pico MLX | Tempo de quantização | H7 |
|---|---|---|---|---|---|
| bf16 | 3,24107 | — | 8,5 GB (avaliação) | — | — |
| GPTQ+ (seqact) | 4,38793 | 0,7386 (0,6864–0,7906) | 14,09 GB | ~506 s/camada | refutada |
| GPTQ-fp32 base | 4,44771 | 0,7287 (0,6769–0,7801) | 15,04 GB | ~486 s/camada (37 332 s) | refutada |

- **ΔNLL seqact − base:** −0,01353 (IC95% −0,01873 a −0,00849). O GPTQ+ vence na mesma escala, mas o ganho é pequeno.
- **Exploratório, com o mesmo tokenizer e as mesmas janelas:**
  - 72B GPTQ+ contra 32B bf16: ΔNLL −0,030 (IC −0,055 a −0,001).
  - 72B base contra 32B bf16: −0,016 (IC −0,043 a +0,013).
- **Limite:** nenhum dos dois roda interativamente em 24 GB. A medida é de qualidade por streaming.

### 12.4 Adendo v4.4 (exploratório): Qwen2.5-32B GPTQ+ a 4 bits, grupo 64 (4,5 bits/peso, 17 GB em disco; `resultados/etapa9/veredito-32b-4b.md`)
- **Quantização:** 64 camadas em 4h39 (~262 s/camada), pico de 11,27 GB, sem aborto.
- **Qualidade (48 janelas):** PPL 4,81337, Q = 0,9392 (IC95% 0,9237–0,9536) contra o 32B bf16.
- **ΔNLL:**
  - contra o 72B GPTQ+ a 3 bits: +0,0925 (IC +0,067 a +0,118);
  - contra o 72B base a 3 bits: +0,0790 (IC +0,053 a +0,105);
  - contra o 32B a 3 bits: −0,1952 (IC −0,238 a −0,159).
- **Velocidade:** falta de memória na GPU (Metal) no primeiro prefill de 512 tokens. O modelo ocupa 18,63 GB contra o máximo recomendado de 19,07 GB, e não cabem as ativações e o cache. Não roda na configuração padrão.
- **Referência, 32B GPTQ-fp32 a 3 bits (14,6 GB):**
  - decodificação 18,22 ± 0,09 tok/s; prefill 279 tok/s;
  - pico MLX 15,3 GB; disponível mínimo 3,1 GB; swap estável.
- **Leitura (§3 do v4.4):** Q < 0,95 e sem velocidade medida, logo **limite**. Nos 24 GB, o único 32B utilizável medido é o de 3 bits (Q 0,773).

## 13. Checksums SHA-256 do código das etapas 8 e 9 (23/11/2026, após a Fase 43; 12 primeiros caracteres)

| Arquivo | Linhas | SHA-256 |
|---|---|---|
| `experimentos/gptq_camada.py` | 414 | `eba6a76b759e` |
| `experimentos/gptq_stream.py` | 171 | `98c1754a4384` |
| `experimentos/avaliar_stream.py` | 73 | `b34d4886d1d6` |
| `experimentos/sgq.py` | 311 | `f3978aaa1a17` |
| `experimentos/sgq_dev.py` | 119 | `eba8e20eb985` |
| `experimentos/sgq_teste.py` | 121 | `c4596e6ca9ef` |
| `experimentos/analise_sgq_teste.py` | 37 | `aa7c5d000734` |
| `experimentos/gptq_mais.py` | 96 | `c1e9ce1dbd9c` |
| `experimentos/analise_gptq_mais.py` | 55 | `1c34df61b275` |
| `experimentos/q_72b.py` | 31 | `1c0d0fc24463` |
| `experimentos/testes_v4.py` | 136 | `679b558df992` |
| `experimentos/testes_v4b.py` | 49 | `4f04a31c0f67` |
| `experimentos/testes_v4c.py` | 39 | `01ce4f27295c` |
| `experimentos/executar_72b.sh` | 49 | `986446b55bb0` |
| `experimentos/executar_9a.sh` | 17 | `f2ae682f7549` |
| `experimentos/executar_v43.sh` | 7 | `2bbd21f7f356` |
| `experimentos/executar_v43_retomar.sh` | 11 | `e8d96f87da3f` |
| `experimentos/executar_gptq_mais_dev.sh` | 11 | `93aec3deccf9` |
| `experimentos/executar_gptq_mais_teste.sh` | 16 | `1460da6b9698` |
| `experimentos/executar_sgq_teste.sh` | 25 | `b82f1e779b2d` |
| `metodologia/protocolo-v4.md` | 106 | `2fedeebf6ae9` |
| `metodologia/protocolo-v4.1.md` | 19 | `522e8e58dc5c` |
| `metodologia/protocolo-v4.2.md` | 17 | `f4745ab5d11e` |
| `metodologia/protocolo-v4.3.md` | 85 | `fcf1920a463d` |
