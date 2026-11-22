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
(preenchido depois do desenvolvimento, antes da tag)
