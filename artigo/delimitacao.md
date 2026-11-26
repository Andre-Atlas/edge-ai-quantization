# Delimitação do artigo: achados, problemas resolvidos e pontos de interesse

Versão de 26/11/2026. Base para o rascunho (`artigo/rascunho-v1.md`). Todos os números vêm dos arquivos de resultado citados; nada aqui foi medido de novo.

> **Diferença em relação ao `manuscrito.md` (10/11):** aquele texto cobre só as etapas 1–5 (modelos de 0,6–4B, protocolos v2/v3). Desde então o estudo mudou de eixo: as etapas 8, 8b e 9 levaram a pergunta para **modelos grandes (32B e 72B) na mesma máquina**. O novo artigo é organizado em torno dessa pergunta, e as etapas antigas viram a base que a sustenta.

---

## 0. Tema e motivação (definidos pelo usuário em 26/11)
- **Tema:** explorar modelos de linguagem de grande escala, de fronteira ou próximos dela, em dispositivos de borda. No nosso caso, um computador pessoal com pouca memória (24 GB), comparado ao que o estado da arte usa (GPUs de datacenter de 80 GB; o 72B em bf16 pede 145 GB).
- **O foco são as análises:** qualidade, memória, velocidade e a fronteira entre o que cabe e o que não cabe. A engenharia aparece como meio.
- **Por que é relevante:**
  - privacidade: os dados não saem do dispositivo;
  - controle dos dados;
  - democratização do acesso;
  - liberdade em relação às assinaturas e aos serviços em nuvem (preço, regras, disponibilidade, conexão).
- **Título adotado:** *Modelos de linguagem de grande escala fora da nuvem: análise experimental da quantização pós-treino de LLMs de até 72 bilhões de parâmetros em um computador pessoal de 24 GB*.

## 1. A pergunta central

**Quanto de um modelo de linguagem grande cabe, e funciona, num notebook de 24 GB?** Ou, de forma testável: um modelo grande comprimido para a borda fica competitivo com a sua versão completa, e com um modelo menor completo que ocupa o mesmo espaço?

Três eixos, medidos sempre na mesma máquina (MacBook Pro M5 Pro, 24 GB de memória unificada):
1. **Qualidade:** Q = PPL_fp / PPL_q (WikiText-2), com IC95% por bootstrap pareado.
2. **Memória:** tamanho, pico de memória e o limite efetivo da GPU (19,07 GB, não os 24 GB nominais).
3. **Velocidade:** prefill e decodificação em tok/s.

## 2. A tese, numa frase

> Na borda, o limite não é o número de parâmetros, mas uma fronteira de memória estreita e implacável. Um 72B comprimido (~30 GB) iguala um 32B completo (~65 GB), mas nenhum dos dois roda nos 24 GB. O 32B a 4 bits (Q 0,94) fica de fora por **0,4 GB**, e o único 32B que roda hoje é o de 3 bits (Q 0,77, 18 tok/s).

## 3. Achados principais (com fonte)

### 3.1 Modelos grandes (etapa 9; o centro do artigo)
| # | Achado | Números | Fonte |
|---|---|---|---|
| G1 | Um 72B de 145 GB foi **quantizado e avaliado inteiro dentro de 24 GB**, por streaming camada a camada | 80 camadas em ~11 h (GPTQ+), pico de 14,1 GB | `veredito-72b.md`, Fases 40–43 |
| G2 | **H7 refutada:** o 72B a 3 bits (3,5 bits/peso) não retém 90% da qualidade | GPTQ+ Q 0,739 (IC 0,686–0,791); base Q 0,729 | `veredito-72b.md` |
| G3 | **O 72B comprimido empata com o 32B completo ou o supera de leve** (exploratório) | PPL 4,388 contra 4,521; ΔNLL −0,030 (IC −0,055 a −0,001) | LOGICA §12.3 |
| G4 | O GPTQ+ vence o GPTQ-fp32 **também na escala de 72B**, mas por pouco | ΔNLL −0,0135 (IC −0,019 a −0,008) | `veredito-72b.md` |
| G5 | **32B a 4 bits: qualidade alta, mas não roda.** Falta memória na GPU (Metal) no primeiro prefill | Q 0,939 (IC 0,924–0,954); pesos de 18,63 GB contra o limite de 19,07 GB | `veredito-32b-4b.md`, Fase 46 |
| G6 | **O único 32B que roda** nos 24 GB | 3 bits: Q 0,773, 14,6 GB, 18,2 ± 0,09 tok/s, swap estável | `velocidade-32b-gptq_fp32-3b.json` |
| G7 | Ordenação da família Qwen2.5 por qualidade absoluta: 72B 3b ≈ 32B bf16 > 32B 4b > 32B 3b | PPL 4,39 / 4,52 / 4,81 / 5,85 | `veredito-32b-4b.md` |

### 3.2 Métodos (etapas 8 e 8b)
| # | Achado | Números | Fonte |
|---|---|---|---|
| M1 | **GPTQ+** (calibração sequencial com ativações do modelo já quantizado + *act-order* com grupos estáticos) reduz a perda a 3 bits em todos os modelos testados: **H8 corroborada (3/3)** | Llama-3.2-3B: Q 0,006 → 0,632; Qwen2.5-1,5B: 0,470 → 0,812; Qwen3-4B: 0,875 → 0,888; SmolLM3-3B: 0,831 → 0,852; custo de ~+5% de tempo | `gptq-mais/veredito.md` |
| M2 | **Método próprio (SGQ) refutado:** a alocação de bits guiada por sensibilidade perdeu do GPTQ-fp32 no mesmo tamanho e custou 2,3–2,4× o tempo: **H5 e H6 refutadas** | Qwen3-4B B3: Q 0,831 contra 0,875 | `sgq-teste/veredito.md` |
| M3 | Causa provável do fracasso do SGQ: a sensibilidade medida por RTN, uma projeção por vez, ignora a compensação de erro do GPTQ e a interação entre projeções | — | LOGICA §10 |

### 3.3 Modelos pequenos (etapas 1–5; base do artigo)
| # | Achado | Números | Fonte |
|---|---|---|---|
| P1 | **O GPTQ padrão do `mlx-lm 0.32.2` produz modelos inválidos (NaN) em 100% dos modelos de 3–4B**, porque a Hessiana é acumulada em bf16 e perde a positividade | 9/9 jobs; λ_min até −403 | manuscrito §4.2 |
| P2 | A correção (Hessiana em fp32) elimina os NaN | 0/10 NaN; Q de 4 bits = 0,963 (SmolLM3-3B) e 0,958 (Qwen3-4B) | `hipoteses-v3.json` |
| P3 | **H4 corroborada:** a compressão se converte em velocidade | E = 0,83–0,87; decodificação 2,9–3,1× mais rápida a 4 bits | `hipoteses.json` |
| P4 | **H3 corroborada:** a degradação abaixo de 4 bits é superlinear, e os métodos com calibração reduzem a perda a 3 bits em ≥ 20% | 5/5 superlinear; 4/5 com redução de −32% a −56% | `hipoteses-v3.json` |
| P5 | **H2 refutada:** modelos maiores não são sistematicamente mais robustos na mesma família | ordem estrita em 1 de 6 células | `hipoteses-v3.json` |
| P6 | **H1 inconclusiva:** 4/5 modelos atingem Q ≥ 0,95 a 4 bits na estimativa pontual, mas não com o IC alargado pelo ruído de semente | σ_cal = 0,0065 | `hipoteses-v3.json` |
| P7 | A razão de perplexidade concorda com a acurácia zero-shot, mas é um teste mais severo | r = 0,952; ρ = 0,941 | manuscrito §4.6 |
| P8 | O MLX decodifica mais rápido que o llama.cpp a 4 bits em todos os modelos | ex.: Qwen3-4B, 104 contra 94 tok/s | manuscrito §4.5 |

## 4. Problemas resolvidos (engenharia que viabilizou o estudo)
Cada item tem um teste de regressão bit a bit: as mudanças de memória não alteram nenhum número.
1. **NaN do GPTQ no mlx-lm**: Hessiana em fp32 (`--hessiana fp32`).
2. **Pico de memória da calibração**: `gptq_camada.py`, `awq_liberar.py` e `dwq_sublote.py`, com 3–4× menos pico e 704/704 tensores idênticos.
3. **Modelos 3–6× maiores que a RAM**: `gptq_stream.py` (quantização) e `avaliar_stream.py` (avaliação). Uma camada por vez, com retomada após interrupção e NLL idêntica à do caminho normal.
4. **Cholesky com NaN em Hessiana mal condicionada** (Qwen2.5 com seqact): amortecimento de reserva, usado só quando há NaN (v4.3.1).
5. **`lm_head` de 1,25 bi de pesos** (intermediário de ~15 GB): GPTQ em blocos de linhas, matematicamente idêntico (12/12 casos; v4.3.2).
6. **Base do 72B abortando por memória**: saídas do bloco original despejadas no disco (v4.3.3).
7. **Congelamento do sistema por falta de memória** (incidente de 22/10): trava `G.vigiar`, que aborta abaixo de um piso de memória livre, com retomada automática.
8. **Falha de memória do 32B a 4 bits**: diagnóstico (limite da GPU ≈ 74% da RAM, não falta de RAM) e caminhos registrados no adendo v4.5.

## 5. Pontos de interesse (o que torna o artigo interessante de ler)
1. **A fronteira da borda é medida em centenas de megabytes.** O 32B a 4 bits falha por ~0,4 GB. O limite real é o *working set* da GPU (19,07 GB), não os 24 GB anunciados.
2. **"Grande comprimido" contra "médio completo" com a mesma qualidade:** o 72B a 3,5 bits/peso iguala o 32B bf16 usando menos da metade da memória (~30 contra ~65 GB).
3. **A escala não protege da quantização.** Na família Qwen2.5 a 3 bits, o Q não cresce com o tamanho (3B 0,81; 32B 0,77; 72B 0,73, método base). Os modelos maiores ganham em qualidade absoluta, não em retenção. *Ressalva:* o número de janelas é diferente (todas contra 48). Precisa ser declarado como observação, não como teste.
4. **"2 bits" não é 2 bits.** O Q2_K do llama.cpp usa 3,3–3,7 bits/peso, e o "2 bits" do MLX com grupo 64 usa 2,5. Comparar por bits nominais engana; o artigo compara por bits reais e tamanho.
5. **Um bug numérico silencioso numa ferramenta popular**, com causa demonstrada (bf16 na Hessiana) e correção de uma linha.
6. **Resultados negativos honestos:** o método próprio (SGQ) falhou, H7 e H2 foram refutadas, e tudo foi decidido por regras escritas antes. Isso é raro em artigos de quantização e é um argumento de credibilidade.
7. **Pré-registro em série:** protocolos v1 → v4.5 com tags no Git, cada emenda antes do resultado que ela poderia afetar.
8. **Reprodutibilidade:** repositório público, checksums SHA-256 do código e NLL por janela gravadas.

## 6. Limitações a declarar
1. **Um único dispositivo** (M5 Pro, 24 GB).
2. **Nos modelos grandes:** só perplexidade no WikiText-2 (48 janelas de 2048 tokens), sem tarefas zero-shot, com uma semente de calibração e só a família Qwen2.5 (modelos base, não Instruct).
3. **72B e 32B bf16** são avaliados por streaming; não há medida de velocidade interativa para eles (o 72B não cabe).
4. **Q mede retenção relativa ao próprio original.** A comparação entre tamanhos usa ΔNLL absoluto, com o mesmo tokenizer e as mesmas janelas.
5. **Os métodos de 2 bits do estado da arte** (QTIP, AQLM, QuIP#) não foram testados por falta de kernel no MLX. Fica como pesquisa futura (`protocolo-v4.5.md` §10).
6. **Fichamentos de Popper e Severino** em palavras próprias, a conferir com a edição antes de citar.

## 7. Ainda em aberto (adendo v4.5; quarta 25/11 não foi executada)
Ficam como espaços reservados no rascunho, marcados com **[PENDENTE]**:

| Experimento | O que responde | Quando |
|---|---|---|
| E1 | Embedding fora da GPU: o 32B a 4 bits passa a rodar? | próxima janela |
| E4a/b (H9) | A rotação de Hadamard melhora o GPTQ+? | próxima janela |
| E4c | 32B GPTQ+R a 3 bits: Q ≥ 0,90 e rodando? | próxima janela |
| E3 | Curva de velocidade com camadas lidas do SSD (inclui o 72B "rodando") | próxima janela |
| E5/E6 | 2 bits com rotação; precisão mista no mesmo tamanho | próxima janela |
| E7 (H10) | Ajuste de escalas por bloco | fim de semana 27–30/11 |
| E4d/E6c | 72B GPTQ+R; 32B misto a 3,5 bits | fim de semana; corte em 8/12 |

**Prazos:** corte dos dados da etapa 9 em 8/12; artigo pronto até 18/12.

## 8. Decisões de forma (propostas; a confirmar)
- **Tipo:** experimental (benchmark pré-registrado em hardware real).
- **Idioma:** português (como os documentos do projeto), com resumo também em inglês. Se o veículo for internacional, traduzir no fim.
- **Fio narrativo:** começar pela pergunta grande (72B no notebook), não pela taxonomia; os modelos pequenos aparecem como o laboratório onde os métodos foram validados antes de ir para a escala.
- **Título:** adotado na §0 (substitui os candidatos anteriores, que ficavam mais na provocação que no tema). Alternativas no mesmo eixo:
  1. *IA de grande escala no computador pessoal: até onde a quantização pós-treino leva LLMs de 72 bilhões de parâmetros em 24 GB de memória*
  2. *Privacidade e autonomia sem nuvem: análise da quantização pós-treino de modelos de linguagem de grande escala num dispositivo de borda de 24 GB*
