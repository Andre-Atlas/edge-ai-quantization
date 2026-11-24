# Processo de desenvolvimento em etapas

> Documento central do andamento do estudo: **o que cada etapa constitui**, **o que foi feito** (com data, commit e evidência) e **o que falta**. Atualizado em 23/11/2026. Regra de origem: cada etapa só começa quando a anterior passa na sua validação. **Na prática** as etapas 3, 6 e 7 correram em paralelo à 2 em 22/10 (sessões separadas, sem dependência de dados entre si), e o código da etapa 5 foi escrito antes da execução da etapa 4; a seção 2 registra a ordem real.
>
> Documentos de apoio: `metodologia/protocolo.md` (v1, congelado), `metodologia/protocolo-v2.md` (vigente para a grade de 5 modelos) `metodologia/protocolo-v3.md` (extensão pré-registrada) e `metodologia/protocolo-v4.md` com os adendos v4.1, v4.2 e v4.3 (etapas 8 e 9); `metodologia/caderno-de-laboratorio.md` (cronologia passo a passo da etapa 4 e fases seguintes, raciocínio de cada ação, decisões e incidentes); `experimentos/LOGICA-QUANTIZACAO.md` (lógica do código e validações).

## 1. Visão geral

| Etapa | Constitui | Validação | Estado (23/11/2026) |
|---|---|---|---|
| 0. Ambiente e piloto | `uv` + Python 3.14.9, mlx-lm 0.32.2; pipeline MLX; piloto no Qwen3-0,6B (4 bits) | FP e os 4 métodos rodam de ponta a ponta | ✅ concluída (22/10) |
| 1. Protocolo | `protocolo.md` (`protocolo-v1`); `protocolo-v2.md` (`protocolo-v2`); `protocolo-v3.md` (`protocolo-v3`) | limiares de H1–H4 fixados antes da rodada final; mudanças só por nova versão | ✅ v1 (22/10) · ✅ v2 (25/10) · ✅ v3 (26/10) |
| 2. Pipeline robusto | `rodar.py`, `avaliar.py`, `matriz.py`, `testes.py`, `testes_v3.py` | `testes.py` (8/8) e `testes_v3.py` (25/25) passam | ✅ concluída e ampliada (22/10–09/11) |
| 3. llama.cpp (K-quants) | `kquant.py` (Q8_0, Q4_K_M, Q3_K_M, Q2_K com imatrix) | Q8_0 ≤ 1% do F16; PPL monotônica entre os tipos | ✅ qualidade (25/10) e velocidade (26/10) dos 5 modelos |
| 4. Matriz completa | `resultados/resultados.csv`: qualidade de 72 jobs da v2 + velocidade isolada (rodadas 1 e 2) | checagens por job; falhas marcadas sem interromper a fila; dados inválidos marcados | ✅ qualidade fechada (59 válidos, 9 inválidos por NaN, 4 excluídos DWQ×SmolLM3) + velocidade (26/10) |
| 4b. Extensão v3 | `matriz-v3.json`, `gptq_fp32`, `rodar_bloco1_v3.sh`, `analise_v3.py` | regressão 704/704 tensores; sanidade 3 bits ($\text{PPL}_{4\text{b}} < \text{PPL}_{3\text{b}} < \text{PPL}_{\text{RTN3}}$) | ✅ Bloco 1 concluído (10/11): 10/10 jobs `gptq_fp32` com 0 NaN; Bloco 2 opcional |
| 5. Análise das hipóteses | `analise.py` → `hipoteses.json`; `analise_h3_nll.py`; concordância $Q \times Q_{\text{acc}}$ e variância $\sigma_{\text{cal}}$ | veredito só pelos critérios do protocolo; diagnósticos secundários explícitos | ✅ fechada para a matriz v2 (09/11): H4 corroborada; H1–H3 inconclusivas; $r(Q, Q_{\text{acc}}) = 0,9520$; $\sigma_{\text{cal}}(Q) = 0,0065$ |
| 6. Painel (GitHub Pages) | `site/` gerado por `exportar_site.py`; `.github/workflows/pages.yml` | abre em desktop e celular, sem erro no console, números iguais ao CSV | ✅ atualizado com a matriz v2 e validação `gptq_fp32` (09/11) |
| 8. Método próprio (SGQ) | `sgq.py`, `sgq_dev.py`, `sgq_teste.py`; protocolo v4/v4.1/v4.2 | regressão uniforme 704/704; desenvolvimento só em 0,6B/1,7B; teste congelado (tag `sgq-congelado`) | ✅ concluída (22/11): **H5 e H6 refutadas** |
| 8b. GPTQ+ | `gptq_camada.py --sequencial --act-order`; `gptq_mais.py`; protocolo v4.3 | opções desligadas = 704/704 idênticos; escolha e H8 pré-declaradas | ✅ concluída (22/11): seqact escolhido; **H8 corroborada** (3/3) |
| 9. Modelo denso de ~70B | `gptq_stream.py`, `avaliar_stream.py`, `executar_72b.sh`, `q_72b.py`; Qwen2.5-32B e 72B | streaming reproduz NLL e tensores bit a bit (`testes_v4b.py`, `testes_v4c.py`); portão de memória ≤ 20 GB | ✅ concluída (23/11): 72B GPTQ+ Q 0,739 e base Q 0,729; **H7 refutada**; GPTQ+ melhor na mesma escala |
| 7. Literatura e redação | 27 fichas (`literatura/fichas/`), script `gerar_tabelas_artigo.py` e manuscrito `artigo/manuscrito.md` | cada afirmação aponta para o CSV/JSON; cada citação com DOI/arXiv conferido | ✅ 27 fichas + índice, 5 tabelas (MD/LaTeX), 4 figuras SVG e manuscrito completo (09/11) |

## 2. Linha do tempo real (linearidade dos experimentos)

| Data | Etapa | Marco | Evidência |
|---|---|---|---|
| 22/10 | — | Estrutura inicial: mapeamento bibliográfico (13 trabalhos) e fundamentação (Popper, Severino) | commit `a33bbc8` |
| 22/10 | 0 | Vertente, análise dos artigos, ambiente `uv`, piloto Qwen3-0,6B; DWQ do piloto | `fbefb28`, `956dd7e`, `resultados/piloto-v0.csv` |
| 22/10 | 1, 2, 3, 6, 7 | Protocolo v1 (tag), pipeline com fases e testes, K-quants (0,6B), painel, rodada 2 da literatura | `a2cf4ad` (tag `protocolo-v1`); sessões "Etapa 3/6/7" |
| 22/10 | 5, 4 | `analise.py` com os critérios da v1; orquestrador da etapa 4; painel com critérios | `b16d534` |
| 22/10 13:34–13:51 | 2 | **Incidente**: o Mac travou duas vezes (3 avaliações em paralelo esgotaram a GPU). Correção: perplexidade uma janela por vez, teto de memória, matriz em série | `40038f7`; `experimentos/README.md` |
| 22/10 | 4 | Agendamento da etapa 4 via `launchd` (00:00, execução única) | `acf5b9d` |
| 23/10 00:01 | 4 | Início da qualidade (89 jobs, um por vez) | `logs/etapa4.log` |
| 23–24/10 | 4 | Paradas e retomadas (pedido do usuário; falta de internet); anomalia de tempo do `0.6B-fp` (8 h 53) | caderno, Fases 1–2 |
| 24/10 | 4 | Lacunas por limitação da ferramenta (GPTQ 3 bits; AWQ no SmolLM3) → mecanismo `excluir` | caderno, Fase 3 |
| 24/10 | 4 | Medição do pico de memória da quantização: estimativa de GPTQ/AWQ estava baixa | caderno, Fase 4 |
| 24/10 | 4 | GPTQ do SmolLM3 com NaN: inspeção dos pesos e teste da Hessiana (causa: bf16) | caderno, Fase 6 |
| 25/10 madrugada | 1, 5 | Rascunho da v2; análise secundária da H3; `analise.py` adaptado | caderno, Fase 7 |
| 25/10 manhã | 4 | Guarda de memória recalibrado; automação (cadeia de jobs, vigia de espera com e-mail) | caderno, Fase 8 |
| 25/10 11h | 4 | GPTQ camada a camada (idêntico ao padrão, 3–4× menos memória) | caderno, Fase 9 |
| 25/10 12–14h | 4 | GPTQ do Llama e do Qwen3-4B também com NaN; causa confirmada nos três modelos | caderno, Fase 10 |
| 25/10 13–16h | 3, 4 | Réplicas de AWQ (ruído ~0,7–0,8%); K-quants dos 5 modelos | caderno, Fase 13 |
| 25/10 15–16h | 4 | DWQ com alvos pré-calculados (não fecha: 20 GB de footprint); AWQ com liberação por bloco (idêntico, 3× menos memória) | caderno, Fases 11–12 |
| 25/10 16:45 | 4 | AWQ a 4 bits do Llama e do Qwen3-4B em execução | `logs/etapa4.log` |
| 25/10 | 1 | `protocolo-v2` vigente (tag); documentação completa; commit e push | commits de 25/10 |
| 26/10–10/11 | 1, 4b, 5 | Protocolo v3 (tag); Bloco 1 da v3 (10 jobs `gptq_fp32`, 0 NaN); H2 refutada, H3 corroborada | caderno, Fases 24–26; `hipoteses-v3.json` |
| 19/11 | 1, 8 | Protocolo v4 (tag), `sgq.py`, adendo v4.1, regressão no Qwen3-0,6B, desenvolvimento rodada 1 | `67ec78c`, `a4643af`; caderno, Fases 27–30 |
| 21/11 | 8 | Limpeza do ambiente, projeto movido para `~/Projetos_pessoais`; variação de 32 amostras; SGQ congelado | caderno, Fases 31–32 |
| 22/11 madrugada–11h | 8 | Adendo v4.2; teste congelado do SGQ: **H5 e H6 refutadas** | tag `sgq-congelado`; `resultados/sgq-teste/veredito.md`; Fases 33–34 |
| 22/11 11h–18h | 9 | `gptq_stream.py`/`avaliar_stream.py` validados; Qwen2.5-32B GPTQ-fp32 3 bits Q 0,773, pico 17,56 GB (portão reprovado) | `58f8ee0`, `5002e7c`; Fases 35–36 |
| 22/11 18h–21h | 8b | Adendo v4.3 (GPTQ+), escolha seqact, H8 corroborada, emenda v4.3.1 (amortecimento de reserva) | `077dbff`, `e01a7fd`, `d19445e`; `resultados/gptq-mais/`; Fases 37–38 |
| 22/11 21h–23h | 9 | Otimizações de memória sem mudar a matemática, retomada; ensaio do 72B aprovado (14,09 GB) | `331ebdb`; Fase 39 |
| 22/11 22h31–23/11 10h55 | 9 | 72B GPTQ+: 80 camadas; falha do `lm_head` → emenda v4.3.2; **Q 0,739, H7 refutada** | `37d209b`, `1203dd0`; Fases 40–41 |
| 23/11 10h54–22h28 | 9 | 72B GPTQ-fp32 base: abortos → emenda v4.3.3; **Q 0,729**; ΔNLL GPTQ+ − base −0,0135 (IC < 0) | `8622abe`, `e3e3af1`, `9b9d067`; Fases 42–43 |

## 3. Requisitos e o que cada etapa constitui

**Etapa 0.** Ambiente reprodutível (`uv.lock`, Python 3.14.9: o 3.15 não tem wheels do PyTorch nem do SentencePiece) e um piloto que prova o pipeline, **sem concluir nada** (uma execução, um modelo).

**Etapa 1.** Definir "qualidade" (`Q = PPL_fp/PPL_q`, mais acurácia zero-shot em 5 tarefas), os critérios de refutação de H1–H4 e a grade experimental, **antes** dos resultados (Popper). O piloto já visto é declarado no próprio protocolo. A v2 registra o que mudou depois da tag sem alterar hipóteses nem limiares.

**Etapa 2.** Fases separadas (*qualidade*, sem medir tempo, e *velocidade*, sempre isolada), retomada, gravação segura com *lock*, semente e commit em cada linha, NLL por janela salva para *bootstrap*.

**Etapa 3.** llama.cpp compilado com Metal e o mesmo texto de calibração; tipos Q8_0, Q4_K_M, Q3_K_M, Q2_K com PPL e KL contra o F16. Só razões contra o próprio F16 são comparadas ao MLX.

**Etapa 4.** 5 modelos × (FP + RTN/GPTQ/AWQ/DWQ × 8/4/3/2 bits) + réplicas de semente do AWQ (4 bits, 0,6B e 1,7B). Qualidade com guarda de memória; velocidade e memória depois, uma por vez, com a máquina ociosa (processos concorrentes dividem GPU e banda de memória e invalidariam a H4).

**Etapa 5.** Bootstrap de 10 000 reamostragens sobre as janelas de PPL; fronteira de Pareto; `hipoteses.json` com corroborada / refutada / inconclusiva e a evidência; regras de contagem da v2 e sensibilidade ao SmolLM3.

**Etapa 6.** Site estático gerado a partir do CSV: contexto, lógica dos testes, gráficos interativos, hipóteses e pontos de melhoria.

**Etapa 7.** Rodada 2025–2026 (DWQ, K-quants, Apple Silicon, KV-cache, MXFP4); fichas de leitura; texto em pt-BR (ABNT) com tabelas e figuras geradas pelos scripts, reutilizáveis na versão em inglês.

## 4. O que foi feito e o que falta, por etapa

### Etapa 0 — ✅
- Feito: ambiente, pipeline, piloto (PPL bf16 20,97 · GPTQ 22,87 · DWQ 23,44 · AWQ 23,99 · RTN 24,33; decodificação ≈ 2× mais rápida, modelo ≈ 3,4× menor).
- Falta: nada.

### Etapa 1 — ✅
- Feito: v1 (tag `protocolo-v1`, 22/10); v2 vigente (tag `protocolo-v2`, 25/10): lacunas da grade, implementações equivalentes de menor memória, falha do GPTQ padrão em 3 de 5 modelos, regras de contagem com dados faltantes, análise secundária pós-hoc da H3, transparência sobre o que já tinha sido visto.
- Falta: nada, salvo se surgir mudança de regra (exigiria v3).

### Etapa 2 — ✅ (ampliada)
- Feito: pipeline e 8/8 testes (22/10); correção do incidente de memória (22/10). Na etapa 4 (25/10): mecanismo `excluir`, guarda de memória recalibrado com medições, medição do pico real de cada quantização (`[pico_quant]`), implementações `gptq_camada.py` e `awq_liberar.py`, coluna `impl`.
- Falta: os testes (`testes.py`) não cobrem as implementações novas; a equivalência delas foi validada à parte (`comparar_gptq.py`).

### Etapa 3 — 🟡
- Feito: `kquant.py`; validação no 0,6B (Q8_0 +0,2% sobre o F16; PPL monotônica); qualidade dos K-quants dos 5 modelos (25/10, `resultados/kquant.csv`).
- Falta: nada (velocidade dos K-quants medida em 26/10, 25 configurações; resultados em `resultados/kquant-velocidade.csv`).

### Etapa 4 — 🟡 (em execução)
- Feito: qualidade de **59 dos 72 jobs** da grade v2 válidos (Qwen3-0,6B e 1,7B completos, com réplicas de AWQ; Llama e Qwen3-4B com FP, RTN e AWQ completos nas quatro larguras; SmolLM3 com FP e RTN); 5 jobs inválidos por NaN (GPTQ do SmolLM3 8/4/2, do Llama 4 e do Qwen3-4B 4); 17 combinações excluídas da grade da v1 (protocolo-v2, seção 3); causa do NaN demonstrada; medições de memória; ferramentas e diagnósticos documentados em `LOGICA-QUANTIZACAO.md`.
- AWQ do Llama-3.2-3B e do Qwen3-4B nas quatro larguras (8, 4, 3 e 2 bits) concluídos em 26/10, todos válidos: a 3 bits superam o RTN com folga (Q 0,81 contra 0,64–0,65); a 4 bits, Llama 0,955 (RTN 0,932) e Qwen3-4B 0,932 (RTN 0,942).
- Nada em execução em 26/10 05h.
- Falta:
  1. ~~AWQ 8/3/2 bits do Llama e do Qwen3-4B~~ — concluídos em 26/10.
  2. ~~GPTQ 8 e 2 bits do Llama e do Qwen3-4B~~ — concluídos em 26/10 (Fase 22): todos NaN; GPTQ inválido em todos os modelos de 3–4B.
  3. ~~DWQ do SmolLM3~~ — cancelado e excluído em 26/10 (D24; memória); a variante com alvos pré-calculados nunca fechou (20 GB de footprint no 0,6B) e não será pursuida.
  4. Linhas antigas de falha do Llama (erro 401, antes da aprovação da Meta): são sobrescritas quando os jobs rodarem.
  5. ~~**Fase de velocidade** (H4)~~ — **concluída em 26/10** (20 min, 59 jobs MLX + 25 K-quants, 0 falhas, integridade do CSV confirmada). H4 **corroborada (provisória)**: E = 0,85 / 0,88 / 0,87 nos modelos de 3–4B (limiar 0,6). Repetida em 26/10 com o app fechado (rodada 2, referência): diferença média de −0,4% nas 59 medidas e H4 inalterada (E = 0,83 / 0,85 / 0,87); K-quants do Qwen3-0,6B variaram ~20% entre rodadas (limitação).
  6. Repetir o tempo do `Qwen3-0.6B-fp` (8 h 53; hipótese de swap; protocolo-v2, 7 C).
  7. Desligar o agendamento `launchd` (`com.edgeai.etapa4`), que continua carregado e tenta disparar todo dia à meia-noite (um marcador impede a repetição).

### Etapa 4b — ✅ Bloco 1 concluído (extensão pré-registrada, protocolo v3)
- **Feito (26/10–10/11):**
  - protocolo v3 (tag `protocolo-v3`);
  - código (GPTQ-fp32 com 3 bits, grade v3 com 52 jobs, `analise_v3.py`, testes `testes_v3.py` 25/25);
  - download dos 4 modelos novos (`Qwen2.5-0.5B`, `1.5B`, `3B` e `Llama-3.2-1B`);
  - validação de regressão 704/704 tensores e validação de sanidade 3 bits no `Qwen3-0,6B` concluídas ($\text{PPL}_{4\text{b}} = 22,58 < \text{PPL}_{3\text{b}} = 40,20 < \text{PPL}_{\text{RTN3}} = 62,26$);
  - **Bloco 1 da v3 100% concluído em 10/11/2026 (`06:19`)** via `experimentos/rodar_bloco1_v3.sh`: todos os 10 jobs de `gptq_fp32` (4 e 3 bits nos 5 modelos da `v2`) executados e avaliados com **0 falhas e 0 `NaN`**, recuperando `SmolLM3-3B` ($Q = 0,9631$ a 4b; $0,8315$ a 3b) e `Qwen3-4B` ($Q = 0,9582$ a 4b; $0,8754$ a 3b) e tornando **conclusivos** os vereditos da `v3` para **H3 (Corroborada: 5/5 na 1ª metade e 4/5 na 2ª metade)** e **H2 (Refutada: 1/6 células monotônicas na família Qwen3)**, além de **H4 (Corroborada)** e **H1 (4/5 modelos $\ge 0,95$ na estimativa pontual; inconclusiva com $\sigma_{\text{cal}}$)**.
- **Falta (opcional, sob demanda — Bloco 2):**
  - Os 4 modelos adicionais da `matriz-v3.json` (`Qwen2.5-0.5B/1.5B/3B` e `Llama-3.2-1B`) permanecem como expansão opcional caso se deseje elevar o poder estatístico de H1 para $N = 9$ modelos.

### Etapa 5 — ✅ (fechada para a matriz v2)
- Feito: `analise.py` com os critérios da v1 (22/10) e as regras da v2 (25/10), sensibilidade ao SmolLM3, testes sintéticos dos ramos; `analise_h3_nll.py` (análise secundária em NLL); e em 09/11 os diagnósticos secundários de **concordância entre perplexidade e acurácia zero-shot** (`concordancia_acuracia`: Pearson $r = 0,9520$, Spearman $\rho = 0,9413$ em $N = 50$ configurações válidas; coincidência do melhor método calibrado a 4 bits em 3 de 4 modelos) e **variância entre sementes de calibração do AWQ 4 bits** (`variancia_replicas_awq`: $\sigma_{\text{cal}}(Q) = 0,0065$, $\text{CV}_{\text{PPL}} = 0,65\text{--}0,75\%$). `resultados/hipoteses.json` final gravado.
- Falta: nada para a matriz v2.

### Etapa 6 — ✅
- Feito: painel (`site/`), exportador (`exportar_site.py`) e publicação automática a cada push na `main`; regenerado com a matriz completa da v2, K-quants e validação `gptq_fp32` da v3 (`site/data/resultados.json`).
- Falta: nada (atualizar novamente caso o Bloco 1 completo da v3 seja executado).

### Etapa 7 — ✅
- Feito: rodada 1 (13 trabalhos) e rodada 2 (#14–#27: 12 acadêmicos + 2 documentos técnicos; metadados conferidos); **27 fichas de leitura estruturadas** (`literatura/fichas/01-shuvo2023efficient.md` a `27-kawrakow2023kquants.md` + `literatura/fichas/README.md`) seguindo Severino + Popper; script reprodutível `experimentos/gerar_tabelas_artigo.py` gerando **5 tabelas** em Markdown e LaTeX (`artigo/tabelas/`) e **4 figuras vetoriais SVG** (`artigo/figuras/`); e **manuscrito científico completo** em português (`artigo/manuscrito.md`, ABNT / Severino + Popper).
- Falta: conferência das páginas na edição física de Popper e Severino pelo autor antes da submissão final.

### Etapa 8 — ✅ (método próprio SGQ; protocolo v4, v4.1 e v4.2)
- **Objetivo:** método próprio SGQ (bits por projeção guiados por sensibilidade, mais a compensação de erro do GPTQ-fp32), com processo e eficiência documentados.
- **Feito (19–22/11):**
  - `sgq.py` com a regressão uniforme 704/704 idêntica ao GPTQ-fp32.
  - Desenvolvimento no Qwen3-0,6B e 1,7B: pior que o GPTQ-fp32 no mesmo tamanho nas duas rodadas (16 e 32 amostras).
  - Congelamento (tag `sgq-congelado`) e teste no Llama-3.2-3B, Qwen3-4B e SmolLM3-3B.
- **Resultado:** **H5 refutada** (B3: 2 contrários e 1 indeterminado) e **H6 refutada** (2,3–2,4× o tempo do GPTQ-fp32; limite 1,5×). Causa provável: a sensibilidade por RTN, uma projeção por vez, subestima o custo dos 2 bits sob compensação de erro. Pelo adendo v4.2, a etapa 9 deixou de usar o SGQ.
- **Falta:** nada (resultado negativo documentado).

### Etapa 8b — ✅ (GPTQ+; adendo v4.3)
- **Objetivo:** reduzir a perda do GPTQ a 3 bits antes do 72B, corrigindo duas diferenças do GPTQ do mlx-lm em relação ao artigo original: calibração com as ativações do modelo original e ordem natural das colunas.
- **Feito (22/11):**
  - `--sequencial` e `--act-order` (grupos estáticos), Hessiana compartilhada e inversa passo a passo, com as opções desligadas dando 704/704 tensores idênticos.
  - Escolha pré-declarada no desenvolvimento: **seqact**.
  - **H8 corroborada** (3/3 modelos de teste com ΔNLL < 0 no IC95%), mais a família Qwen2.5 (1,5B e 3B) confirmando.
  - Emenda v4.3.1: amortecimento de reserva, só quando há NaN.
- **Falta:** nada.

### Etapa 9 — ✅ (modelo denso de ~70B; protocolo v4 e adendo v4.3)
- **Objetivo:** quantizar o Qwen2.5-72B, que não cabe nos 24 GB, camada a camada, com avaliação por streaming. A escada foi Qwen3-4B (validação) → Qwen2.5-32B → 72B.
- **Feito (22–23/11):**
  - Ferramentas de streaming validadas bit a bit.
  - 32B GPTQ-fp32 3 bits: Q 0,773 (0,729–0,813), com pico de 17,56 GB, que reprovou no portão de 16 GB.
  - Adendo v4.3: novo portão de ≤ 20 GB e trava de 2,5 GB livres.
  - 72B GPTQ+ e 72B GPTQ-fp32 base, com as emendas de memória v4.3.2 (`lm_head` em blocos de linhas) e v4.3.3 (base por streaming), ambas idênticas bit a bit.
- **Resultado (48 janelas, 3 bits com grupo 64 = 3,5 bits/peso, ~30 GB):**
  - GPTQ+: Q **0,739** (0,686–0,791).
  - Base: Q **0,729** (0,677–0,780).
  - **H7 refutada** com os dois métodos.
  - ΔNLL GPTQ+ − base: −0,0135 (IC −0,0187 a −0,0085).
  - Exploratório: o 72B comprimido empata com o 32B bf16 (~65 GB) ou o supera de leve (GPTQ+: ΔNLL −0,030, IC −0,055 a −0,001).
- **Limites:** o 72B a 3,5 bits/peso não roda interativamente em 24 GB (sem medida de velocidade nem de tarefas), e há uma semente só.
- **Falta (opcional):** GPTQ+ no 32B, para comparar a escala com o mesmo método; incorporar as etapas 8 e 9 ao manuscrito (corte 8/12, prazo 18/12).

## 5. Resultados obtidos até aqui (resumo)

- **Pipeline (etapa 2, Qwen3-0,6B):** RTN repetido dá PPL idêntica (24,3302); PPL monotônica 21,04 (8b) ≤ 24,33 (4b) ≤ 62,26 (3b) ≤ 748 573 (2b); 8 bits a 0,35% do FP.
- **K-quants (etapa 3, 5 modelos, razão PPL_F16/PPL):** Q8_0 0,998–1,000 · Q4_K_M 0,939–0,975 · Q3_K_M 0,861–0,937 · Q2_K 0,497–0,747; decodificação até 2,70× mais rápida que F16 em 3–4B.
- **Matriz MLX (etapas 4 e 5, 59 configurações válidas + 9 inválidas por NaN):** 8 bits sem perda ($Q \ge 0,996$); colapso em 2 bits em todos os métodos; a 3 bits os métodos com calibração superam o RTN com folga (+16 a +21 pp de $Q$); ruído entre sementes do AWQ $\sigma_{\text{cal}}(Q) = 0,0065$ ($\text{CV}_{\text{PPL}} \approx 0,65\text{--}0,75\%$); forte concordância entre retenção de perplexidade e acurácia zero-shot ($r = 0,9520$, $\rho = 0,9413$); **H4 corroborada** ($E = 0,83\text{--}0,87 \ge 0,60$ nos modelos de 3–4B); GPTQ padrão do `mlx-lm 0.32.2` falha (`NaN`) em todos os modelos de 3–4B por arredondamento em `bfloat16` da Hessiana, corrigido por `gptq_fp32` (`--hessiana fp32`).
- **Literatura e manuscrito (etapa 7):** 27 obras fichadas (`literatura/fichas/`) e artigo completo redigido em `artigo/manuscrito.md` com tabelas e figuras geradas diretamente dos CSVs/JSONs.
- **Método próprio SGQ (etapa 8):** H5 e H6 refutadas; o SGQ a B3 perde do GPTQ-fp32 de 3 bits no Qwen3-4B (Q 0,831 contra 0,875) e no SmolLM3-3B (0,769 contra 0,831), e custa 2,3–2,4× mais tempo.
- **GPTQ+ (etapa 8b, 3 bits):** H8 corroborada. Llama-3.2-3B 0,632 contra 0,006, Qwen3-4B 0,888 contra 0,875, SmolLM3-3B 0,852 contra 0,831, Qwen2.5-1,5B 0,812 contra 0,470, Qwen2.5-3B 0,838 contra 0,810.
- **Qwen2.5-72B (etapa 9, 3,5 bits/peso):** GPTQ+ Q 0,739 e base Q 0,729, com H7 refutada. O GPTQ+ é melhor na mesma escala (ΔNLL −0,0135, IC < 0). O 72B comprimido (~30 GB) empata com o Qwen2.5-32B bf16 (~65 GB) ou o supera de leve.
