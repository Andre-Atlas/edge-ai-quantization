# Adendo v4.5 ao protocolo v4 (24/11/2026, escrito antes de qualquer código ou execução): caber nos 24 GB e GPTQ+ com rotação

## 1. Motivação
O adendo v4.4 (Fase 46) deixou dois resultados:
- O Qwen2.5-32B GPTQ+ a 4 bits tem Q = 0,939 (IC95% 0,924–0,954). Na configuração padrão, porém, **não roda**: ocupa 18,63 GB de pesos contra 19,07 GB de limite recomendado da GPU, e o Metal falha por falta de memória no primeiro prefill.
- O único 32B que roda nos 24 GB é o de 3 bits, com Q 0,773 e 18,2 tok/s.

O usuário perguntou se algum método moderno mantém a qualidade e cabe na máquina. A resposta, da literatura:
- Um 72B denso teria de ficar em ~2 bits por peso.
- Nessa faixa, só os métodos vetoriais ou em treliça (QTIP, AQLM/PV-Tuning, QuIP#) seguram a qualidade, e nenhum deles tem kernel no MLX nem é quantizável nesta máquina.
- O que se pode transferir ao nosso método é a **rotação de incoerência**: uma Hadamard aleatória antes da quantização, a ideia do QuIP e do QuIP# (Chee et al., 2023; Tseng et al., 2024), parente da QuaRot e da SpinQuant.

O usuário pediu este adendo, com execução na **quarta 25/11** (horário a combinar com ele). Nada roda antes da sua confirmação.

## 2. Experimentos, em ordem de prioridade
Se a janela acabar, o que faltar fica para o fim de semana (sexta 27/11 18h → segunda 30/11), antes do corte de 8/12.

| # | O quê | Tempo de máquina (estimado) | Depende de |
|---|---|---|---|
| E0 | Testes de regressão e de unidade do código novo | ~10 min | — |
| E1 | 32B GPTQ+ 4 bits (o já quantizado) com o **embedding fora da GPU**: velocidade | ~15 min | E0 |
| E4a | GPTQ+R: escolha da configuração nos modelos de desenvolvimento | ~20 min | E0 |
| E4b | GPTQ+R: H9 nos modelos de teste e na família Qwen2.5 | ~1,5 h | E4a |
| E3 | Curva de geração com camadas lidas do SSD (32B 4 bits e 72B 3 bits) | ~45 min | E0 |
| E4c | 32B GPTQ+R 3 bits: qualidade e velocidade | ~5 h | portão da §5.4 |
| E2 | 32B GPTQ+ 4 bits com grupo 128 e embedding a 4 bits | ~5 h | só se E1 falhar |
| E4d | 72B GPTQ+R 3 bits (H7b) | ~12 h | E4c; fim de semana |

## 3. E1: embedding fora da GPU (sem nova quantização)
**Ideia.** No Qwen2.5-32B o embedding não é amarrado ao `lm_head` (`tie_word_embeddings: false`). Ele tem 152 064 × 5120 pesos, ~0,63 GB a 6 bits, e cada token lê só uma linha dele. Fora da memória Metal, o pico estimado cai de ~19,3 para ~18,7 GB.

**Implementação (`experimentos/embedding_fora.py`):**
1. O embedding a 6 bits já gravado é desquantizado uma única vez, em blocos de linhas, com o próprio `mx.dequantize`. O resultado vai para um arquivo `embedding-bf16.npy` (bf16 guardado como uint16) na pasta do modelo, com 1,56 GB.
2. Na carga, o `embed_tokens` é trocado por um módulo que lê as linhas pedidas desse arquivo por `numpy.memmap` (memória paginável, que não entra no limite da GPU) e as converte em `mx.array`.
3. A `QuantizedEmbedding` do MLX faz exatamente a mesma conta sobre as linhas indexadas, então a saída deve ser idêntica bit a bit.

**Testes (E0):**
- Saída do módulo novo contra a `QuantizedEmbedding` original para **todos** os 152 064 ids, em blocos: igualdade bit a bit.
- NLL da janela 0 com o modelo carregado inteiro contra a do `avaliar_stream`: diferença < 1e-3. Os caminhos de código são diferentes, mas os pesos são os mesmos.

**Medida.** `velocidade_32b.py` com a mesma configuração da v4.4: prompt de 512, 128 gerados, 1 aquecimento + 5 rodadas, trava de 1,0 GB. A qualidade não é medida de novo: os pesos são os mesmos, e o Q de 0,939 vale.

**Leitura, declarada antes:**
- Considera-se que o 32B a 4 bits **roda nos 24 GB** se:
  - não houver falta de memória nem aborto;
  - o swap não crescer mais que 0,25 GB entre o início e o fim;
  - o coeficiente de variação da decodificação entre as 5 rodadas for menor que 5%.
- Caso contrário, isso fica registrado como limite, e o E2 passa a valer.

**Fora deste adendo:** aumentar o `iogpu.wired_limit_mb`. É uma mudança de sistema que exige sudo e fica a critério do usuário.

## 4. E2 (condicional): grupo 128 e embedding a 4 bits
Só roda se o E1 não cumprir a leitura da §3.
- Configuração: GPTQ+ (seqact), 4 bits, **grupo 128** (4,25 bits por peso), embedding a **4 bits** com grupo 64, `lm_head` a 4 bits, semente 0, Hessiana fp32. Tamanho estimado: ~17,4 GB, com o embedding fora da GPU como no E1.
- Medidas iguais às da v4.4: Q e ΔNLL nas 48 janelas contra o 32B bf16, o 32B 4 bits grupo 64 e o 72B GPTQ+ 3 bits; mais a velocidade.
- A leitura da §3 vale também aqui.

## 5. E4: GPTQ+R, o GPTQ+ com rotação de incoerência
### 5.1 Método (opção `--rotacao`, desligada por padrão, em `gptq_camada.py` e `gptq_stream.py`)
Para cada camada linear quantizada (q, k, v, o, gate, up, down e `lm_head`; o embedding fica fora), com entrada de dimensão n:
- **Rotação** R = H_b · diag(s):
  - s é um vetor de sinais ±1 sorteados com semente 0, um por grupo de camadas com a mesma entrada (q/k/v compartilham um; gate/up, outro).
  - H_b é a Hadamard normalizada (1/√b).
  - Se n = m·2^k, com m ∈ {1, 12, 20, 28} e 2^k ≤ 8192, H é a transformada inteira (`mx.hadamard_transform`). Senão, é diagonal por blocos, com b igual à maior potência de 2 que divide n. Exemplos: down_proj do 32B, 27 648 → b = 1024; do 72B, 29 568 → b = 128.
- **Quantização:** o GPTQ+ (seqact) é aplicado a W' = W Rᵀ, com a Hessiana rotacionada H' = R H Rᵀ. A Hessiana é a mesma capturada hoje, girada nos dois lados. O act-order passa a usar diag(H').
- **Inferência:** y = Q(W') · (R x). A rotação da entrada é feita em tempo de execução por um módulo que envolve a camada quantizada. Os sinais e o tamanho de bloco ficam em `rotacao.safetensors` e `rotacao.json`, na pasta do modelo.
- `avaliar.py`, `avaliar_stream.py` e `velocidade_32b.py` aplicam o módulo quando `rotacao.json` existe. Sem ele, nada muda.
- **O que não é:** nem QuIP# completo (sem o reticulado E8, sem ajuste fino) nem QuaRot (sem rotação fundida no fluxo residual). É a rotação de incoerência do QuIP aplicada sobre o nosso GPTQ+.

### 5.2 Testes de correção (E0, antes de qualquer resultado)
1. **Rotação sem quantização:** com W' = W Rᵀ em fp32 e o módulo de entrada, a saída é igual a W x com erro relativo < 1e-5, em todos os tamanhos que aparecem nos modelos. Inclui os casos em blocos (8960, 9728, 11 008, 27 648, 29 568).
2. **Hessiana girada:** R H Rᵀ, calculada pela transformada, igual à Hessiana de R x capturada direto (erro relativo < 1e-5).
3. **Regressão:** com `--rotacao` desligada, `testes_v4b.py` continua com 704/704 tensores e NLL idênticos, e `testes_v4.py` e `testes_v4c.py` passam sem falhas.
4. **Ida e volta:** o modelo quantizado com rotação, gravado e recarregado, dá a mesma NLL na janela 0 que o objeto em memória.

### 5.3 Escolha da configuração (E4a, pré-declarada)
- Modelos de desenvolvimento: Qwen3-0,6B e Qwen3-1,7B, 3 bits, grupo 64, semente 0, Hessiana fp32. A referência é o seqact já medido (`resultados/gptq-mais/gptq-mais.csv`).
- Configurações: `seqR` (sequencial + rotação, sem act-order) e `seqactR` (sequencial + act-order + rotação).
- **Regra:**
  - Vence a de menor ΔNLL médio (média dos dois modelos) contra o seqact.
  - Se os IC95% das duas se sobrepuserem nos dois modelos, fica a `seqR`, a mais simples.
  - Se nenhuma tiver ΔNLL < 0 contra o seqact nos dois modelos, o E4 para aqui e o resultado é registrado.
- A escolha é registrada na §8 deste adendo antes do E4b.

### 5.4 H9 (E4b) e portão do 32B
**H9.** Com o mesmo tamanho (3 bits, grupo 64), o GPTQ+R perde menos que o GPTQ+ (seqact).
- **Modelos de teste**, com o seqact já medido: Qwen3-4B, Llama-3.2-3B e SmolLM3-3B, em todas as janelas, como na v4.3.
  - Por modelo: *sim* se o IC95% do ΔNLL (R − seqact) for < 0; *contrário* se o limite inferior for ≥ 0; *indeterminado* nos demais casos.
  - **Corroborada** com 3 de 3 *sim*; **refutada** com 2 ou mais *contrários*; **inconclusiva** nos demais casos.
- **Família do alvo**, sem veredito: Qwen2.5-1,5B e Qwen2.5-3B, contra o seqact já medido.
- **Portão do 32B (E4c):** o GPTQ+R segue para o 32B se for *sim* em pelo menos 2 dos 3 modelos de teste **e** tiver ΔNLL < 0 (IC95%) no Qwen2.5-3B. Senão, o E4 para aqui e o resultado é registrado.
- **Velocidade nos modelos de teste:** `avaliar.velocidade` no Qwen3-4B, com e sem rotação, para medir o custo da transformada em tempo de execução.

### 5.5 E4c: Qwen2.5-32B GPTQ+R a 3 bits
- Configuração: a escolhida na §5.3, 3 bits, grupo 64 (3,5 bits por peso, ~14,6 GB), embedding a 6 bits, `lm_head` a 3 bits como no 32B GPTQ-fp32 3 bits, por streaming com `--retomar`.
- **Ensaio de memória** (`--max-camadas 2`): o pico precisa ficar ≤ 20 GB. A rotação da Hessiana da down_proj acrescenta uma matriz de 27 648² em fp32, cerca de 3,1 GB.
- **Medidas:**
  - Q nas 48 janelas contra o 32B bf16;
  - ΔNLL contra o 32B GPTQ-fp32 3 bits, o 32B GPTQ+ 4 bits e o 72B GPTQ+ 3 bits;
  - velocidade com `velocidade_32b.py`, comparada com os 18,2 tok/s do 32B 3 bits sem rotação.
- **Leitura, exploratória e declarada antes:**
  - Q ≥ 0,90 e a leitura da §3 cumprida: o 32B GPTQ+R a 3 bits é um modelo utilizável de alta qualidade nos 24 GB.
  - 0,773 < Q < 0,90: ganho registrado, mas o modelo continua limitado.
  - Q ≤ 0,773: sem ganho.

### 5.6 E4d: Qwen2.5-72B GPTQ+R a 3 bits (fim de semana)
- Roda só se o E4c der ΔNLL < 0 (IC95%) contra o 32B GPTQ-fp32 3 bits.
- Mesma configuração do 72B da v4.3, 3 bits e grupo 64, com a rotação e o ensaio de 2 camadas (pico ≤ 20 GB).
- **H7b:** a regra da H7, aplicada ao GPTQ+R. Corroborada se o limite inferior do IC95% de Q for ≥ 0,90; refutada se o limite superior for < 0,90; inconclusiva nos demais casos.
- ΔNLL contra o 72B GPTQ+ e contra o 72B base, ambos a 3 bits.
- Declarado: continua não rodando interativamente nos 24 GB (~30 GB). O E3 dá a velocidade por streaming.

## 6. E3: curva de geração com camadas lidas do SSD
**Implementação (`experimentos/gerar_stream.py`):**
- Mantém residentes as primeiras camadas, o embedding e o `lm_head`, até um orçamento de memória fixo.
- As demais são lidas do seu arquivo `model-LNNNNN.safetensors` a cada passo de geração e soltas em seguida.
- Usa a mesma geração gulosa e o mesmo cache KV do `mlx_lm`.
- O cache de páginas do sistema **não** é esvaziado (isso exigiria sudo). A medida reflete o uso real e é declarada assim.

**Teste (E0):** no Qwen3-0,6B, com metade das camadas lidas do disco, os tokens gerados (gulosos, 64 tokens) são idênticos aos do modelo carregado inteiro.

**Configurações:**

| Modelo | Lido do disco por token |
|---|---|
| 32B GPTQ+ 4 bits | ~2 GB (7 camadas) |
| 32B GPTQ+ 4 bits | ~4 GB (15 camadas) |
| 72B GPTQ+ 3 bits | orçamento residente de 15 GB, o resto do disco (~15 GB) |

**Medidas:** prompt de 128 tokens, 32 gerados, 1 aquecimento e 3 rodadas. Para cada rodada:
- prefill e decodificação em tok/s;
- bytes lidos por token;
- memória disponível mínima e swap.

**Leitura, exploratória e sem limiar:** os pontos montam a curva de qualidade contra velocidade da etapa 9. O Q de cada modelo já foi medido, porque os pesos são os mesmos.

## 7. Regras gerais
- Mesmas janelas, tokenizer, bootstrap pareado (10 000 reamostragens, semente 0) e travas de memória da v4.3:
  - 2,5 GB na quantização;
  - 1,5 GB na base por streaming;
  - 1,0 GB na velocidade.
- Nenhuma execução em paralelo.
- Uma fase do caderno por experimento, um commit local por marco (push só a pedido) e um e-mail ao usuário por marco.
- Os SHA-256 do código novo entram no LOGICA (§13) antes da primeira execução.
- Tag `protocolo-v4.5` neste commit, antes de qualquer código.

## 8. Registro da escolha do E4a
(a preencher na quarta, antes do E4b)
