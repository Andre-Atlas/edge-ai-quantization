# Adendo v4.3 ao protocolo v4 (22/11/2026, escrito antes de qualquer execução do GPTQ+)

**Motivo.** Na 9a, o Qwen2.5-32B com GPTQ-fp32 de 3 bits (3,5 bits por peso) deu Q = 0,773 (IC95% 0,729–0,813), com pico de
17,56 GB, acima do portão de 16 GB. O usuário pediu para melhorar o método e manter o foco no **Qwen2.5-72B**: o modelo grande
quantizado, no ambiente de borda, contra a sua versão completa. Ficam fora do escopo, por decisão do usuário: o 32B com o método
novo, os modelos de fronteira (7B/14B) e as tarefas zero-shot.

## 1. GPTQ+ (`experimentos/gptq_camada.py`; opções desligadas por padrão)
- `--sequencial`: as ativações passadas ao bloco seguinte saem do bloco **já quantizado** (GPTQ do artigo). O padrão do mlx-lm
  usa as do modelo original.
- `--act-order`: as colunas são processadas por diag(H) decrescente, com grupos estáticos (escalas e vieses de cada grupo
  calculados sobre W original, na ordem natural, como `static_groups` do AutoGPTQ). Mantém o formato do `mx.quantize`.
- **Memória (matemática idêntica):** uma Hessiana por entrada distinta (q/k/v e gate/up compartilham), inversa avaliada passo a
  passo e soltura das Hessianas já usadas. Regressão: com as opções desligadas, 704/704 tensores idênticos no Qwen3-0,6B, NLL
  idêntica por streaming, `testes_v4.py` sem falhas.

## 2. Escolha da configuração (pré-declarada)
- Modelos de desenvolvimento: Qwen3-0,6B e Qwen3-1,7B, a 3 bits com grupo 64, semente 0, Hessiana fp32.
- Configurações: `seq`, `act` e `seqact`, contra a base (o GPTQ-fp32 já medido).
- **Regra:** vence a de menor ΔNLL médio (média dos dois modelos) contra a base. Se o IC95% do ΔNLL da vencedora se sobrepuser
  ao de uma configuração mais simples nos dois modelos, fica a mais simples (ordem de simplicidade: seq, act, seqact).
  Se nenhuma tiver ΔNLL < 0 nos dois modelos, o 72B roda com o GPTQ-fp32 base.
- A escolha é registrada aqui (seção 6), e a tag `protocolo-v4.3` vem antes de qualquer execução nos modelos de teste e no 72B.

## 3. Confirmação em modelos menores (H8)
**H8.** Com o mesmo tamanho (3 bits, grupo 64), o GPTQ+ perde menos que o GPTQ-fp32.
- Por modelo de teste (Llama-3.2-3B, Qwen3-4B, SmolLM3-3B): *sim* se o IC95% do ΔNLL (GPTQ+ − GPTQ-fp32) < 0; *contrário*
  se o limite inferior ≥ 0; *indeterminado* nos demais casos.
- **Corroborada** com 3 de 3 *sim*; **refutada** com 2 ou mais *contrários*; **inconclusiva** nos demais casos.
- **Família do alvo (sem veredito, com portão):** Qwen2.5-1,5B e 3B. Para cada um: bf16, GPTQ-fp32 e GPTQ+ a 3 bits, todas as
  janelas.
- **Portão do 72B:** o 72B roda com o GPTQ+ se ele for *sim* em pelo menos 2 dos 3 modelos de teste **e** tiver ΔNLL < 0 (IC95%)
  no Qwen2.5-3B. Senão, roda com o GPTQ-fp32 base.

## 4. Qwen2.5-72B
- Ensaio de memória: `gptq_stream.py --max-camadas 2`. **Portão: pico MLX ≤ 20 GB** (substitui os 16 GB da v4). A trava de
  2,5 GB livres continua.
- Quantização: `gptq_stream.py` a 3 bits, grupo 64 (3,5 bits por peso), com o método escolhido.
- Avaliação: `avaliar_stream.py` nas 48 primeiras janelas, bf16 e quantizado. Q com IC95% por bootstrap pareado (10 000
  reamostragens, semente 0).
- **H7** (da v4, agora com o método escolhido): corroborada se o limite inferior do IC95% de Q for ≥ 0,90; refutada se o limite
  superior for < 0,90; inconclusiva nos demais casos.
- Se houver tempo até terça (24/11) 06:00, o outro método também roda no 72B, sem veredito, para medir o ganho na mesma escala.
- Declarado: o 72B a 3,5 bits por peso (~32 GB) não roda interativamente em 24 GB; a medida é de qualidade por streaming.

## 5. Janela de execução
Do domingo, 22/11, às 19h até terça, 24/11, às 06:00. Terça e quinta ficam sem execuções. O corte da etapa 9 continua em 8/12/2026.

## 6. Registro da escolha
Desenvolvimento concluído em 22/11/2026, 19:25 (`experimentos/resultados/gptq-mais/gptq-mais.csv`; 3 bits, grupo 64):

| Modelo | Base (GPTQ-fp32) | seq | act | seqact |
|---|---|---|---|---|
| Qwen3-0,6B: Q | 0,522 | 0,600 | 0,559 | 0,557 |
| Qwen3-0,6B: ΔNLL (IC95%) | — | −0,140 (−0,146 a −0,133) | −0,070 (−0,078 a −0,061) | −0,065 (−0,075 a −0,056) |
| Qwen3-1,7B: Q | 0,544 | 0,567 | 0,794 | 0,834 |
| Qwen3-1,7B: ΔNLL (IC95%) | — | −0,043 (−0,067 a −0,016) | −0,379 (−0,404 a −0,357) | −0,428 (−0,454 a −0,405) |

ΔNLL médio: seq −0,091; act −0,224; **seqact −0,247**. Nenhuma configuração mais simples tem IC sobreposto ao do seqact nos
dois modelos (no 1,7B, o limite inferior do act, −0,4037, fica acima do superior do seqact, −0,4049). **Escolhida: seqact**
(`--sequencial --act-order`). ΔNLL < 0 nos dois modelos, logo o GPTQ+ segue para a confirmação (seção 3). Observação: no
0,6B, seq sozinho foi melhor que seqact; a regra usa a média, pré-declarada.

## 7. Emenda v4.3.1 (22/11/2026, 21h, antes do 72B)
Na confirmação, o Qwen2.5-1,5B com seqact teve NaN na inversa da Hessiana da `mlp.down_proj` da camada 2 (40 109 446 NaN). O
mesmo modelo com a base e os outros 5 modelos com seqact não tiveram NaN. A causa provável é o Cholesky em fp32 de uma Hessiana mal
condicionada. Os Qwen2.5 têm ativações enormes na entrada da `down_proj`, e as ativações do bloco quantizado mudam essa matriz.
O 72B é da mesma família, então a fila foi parada antes de ele começar.
**Mudança:** `inversa_da_hessiana` repete com amortecimento 10× e 100× maior (0,1 e 1,0 da média da diagonal) **só quando** a
inversa sai com NaN. Com o primeiro valor (0,01, o do mlx-lm), o resultado é bit a bit o de antes: `testes_v4.py` e `testes_v4b.py`
sem falhas. O log registra cada uso do amortecimento maior. Custo de memória: a Hessiana fica viva durante a inversa (+1 matriz,
3,5 GB no 72B). Isso é coberto pelo ensaio de 2 camadas (portão de 20 GB).
Resultados já obtidos (Qwen2.5-3B, Qwen3-4B, Llama-3.2-3B, SmolLM3-3B, desenvolvimento) não tiveram NaN e não mudam. Só o
seqact do Qwen2.5-1,5B é refeito.

## 8. Emenda v4.3.2 (23/11/2026, 10h, depois das 80 camadas do 72B e antes de qualquer avaliação)
O GPTQ do `lm_head` do 72B (1,25 bi de pesos) estourou a trava de memória na etapa final. **Mudança:** o `lm_head` passa a ser
quantizado em blocos de 16 384 linhas, com a mesma Hinv e a mesma permutação. Isso é matematicamente o mesmo, porque no GPTQ as
linhas são independentes. `testes_v4c.py` confirma: 12/12 casos bit a bit idênticos ao GPTQ da matriz inteira. As camadas já
gravadas não mudam, e nenhum resultado foi visto antes da mudança.

## 9. Emenda v4.3.3 (23/11/2026, 11h30, antes de qualquer resultado da base no 72B)
No GPTQ-fp32 base (sem o modo sequencial), as saídas do bloco original passam a ficar no disco enquanto o bloco é quantizado
(`despejar=True` no `gptq_stream`). A mudança é só de memória e não altera os valores: `testes_v4b.py` deu 704/704 tensores e
NLLs idênticos. Motivo: a base no 72B abortou na camada 2 pela trava de 2,5 GB livres. As entradas do bloco também são soltas depois da calibração (idêntico). Mesmo assim restaram quedas breves na troca de camada (mínimo medido de 2,18 GB), e a trava da base passou a 1,5 GB. É operacional e não muda nenhum valor.
