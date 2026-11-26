# Cabe um gigante num notebook? Quantização pós-treino de LLMs de 0,6B a 72B em 24 GB de memória unificada

*Rascunho v1, 26/11/2026. Base: `artigo/delimitacao.md`. Substitui o eixo do `manuscrito.md` (10/11), cujo texto das etapas 1–5 será reaproveitado nas seções 3 e 4. Marcas: **[PENDENTE]** = depende do adendo v4.5; **[REF]** = referência a incluir no `.bib`; **[CONFERIR]** = número ou afirmação a checar antes da versão final.*

---

## Resumo
*(Escrever por último. Estrutura prevista, cerca de 250 palavras:)*
- **Contexto:** levar LLMs para a borda esbarra na memória.
- **Pergunta:** um modelo grande comprimido compete com versões completas e com modelos menores, na mesma máquina de 24 GB?
- **Método:** quantização pós-treino de 0,6B a 72B, num MacBook Pro M5 Pro, com hipóteses pré-registradas e IC95% por bootstrap pareado.
- **Resultados:** o 72B a 3,5 bits/peso iguala o 32B completo (H7 refutada, Q 0,74). O 32B a 4 bits (Q 0,94) não roda por 0,4 GB. O GPTQ+ (H8) melhora a perda a 3 bits. O GPTQ do mlx-lm gera NaN em modelos de 3–4B.
- **Conclusão:** na borda, o limite é uma fronteira de memória estreita, e a escolha certa depende de bits reais, não nominais.

---

## 1. Introdução

Na forma original, um modelo de linguagem de 72 bilhões de parâmetros ocupa 145 GB, quase seis vezes a memória do notebook em que este estudo foi feito. Ainda assim, depois de onze horas de processamento, ele estava inteiro ali. Comprimido para cerca de 30 GB e avaliado uma camada por vez, previa o texto com a mesma precisão de um modelo de 32 bilhões de parâmetros em versão completa, que ocupa 65 GB. É um resultado animador, mas a frase seguinte é a que importa: **nenhum dos dois roda** na máquina. E o candidato mais promissor, o mesmo modelo de 32 bilhões a 4 bits, que retém 94% da qualidade original, fica de fora por menos de meio gigabyte.

Este artigo trata dessa fronteira estreita. Executar modelos de linguagem no próprio dispositivo, sem servidor nem conexão, deixou de ser curiosidade técnica. É uma exigência de privacidade, de custo, de latência previsível e de operação desconectada [SHUVO et al., 2023; MENGHANI, 2023]. Entre essas vantagens e o usuário fica um obstáculo físico. Para gerar cada palavra, o modelo precisa ler da memória **todos** os seus pesos. A geração é limitada pela largura de banda e pela capacidade de memória, não pelo poder de cálculo [GHOLAMI et al., 2022; BENAZIR; LIN, 2026]. Em computadores com memória unificada, como os Apple Silicon, o problema é mais sutil: CPU, GPU e sistema operacional dividem o mesmo espaço físico. Um pico de memória no lugar errado não produz só lentidão; pode congelar a máquina inteira. Isso aconteceu neste estudo e moldou boa parte da sua engenharia.

A resposta habitual a esse obstáculo é a **quantização pós-treino**: representar cada peso com 4, 3 ou 2 bits, em vez de 16, sem treinar o modelo de novo. A literatura oferece uma família de métodos para isso, entre eles RTN, GPTQ [FRANTAR et al., 2023], AWQ [LIN et al., 2024], DWQ [MLX TEAM, 2026] e os K-quants do llama.cpp [KAWRAKOW, 2023]. Esses métodos, porém, foram concebidos e avaliados quase sempre em GPUs de datacenter, com memória dedicada e folgada. Os estudos recentes sobre Apple Silicon comparam sobretudo ambientes de execução e tratam a quantização como um parâmetro fixo, em geral "4 bits" [RAJESH et al., 2025; JAVAT; KAZAKOV, 2026; BARRIOS, 2026]. Faltam respostas a perguntas que um usuário de borda faz de fato:
- Qual método usar, e com quantos bits, numa máquina real e limitada?
- O que se perde ao descer de 4 para 3 ou 2 bits?
- Vale mais um modelo grande muito comprimido ou um modelo menor quase intacto?

Respondemos a essas perguntas em três atos, todos no mesmo MacBook Pro com chip M5 Pro e 24 GB de memória unificada.

1. **Laboratório (0,6 a 4 bilhões de parâmetros).** Comparamos cinco métodos de 8 a 2 bits em cinco modelos, com mais de cem configurações, medindo qualidade, memória e velocidade. Ali encontramos um defeito numérico silencioso no GPTQ do `mlx-lm`, a biblioteca de referência para Apple Silicon. A Hessiana era acumulada em `bfloat16`, e todos os modelos de 3–4B saíam inválidos. A correção é de uma linha.
2. **Métodos.** Propusemos um método próprio de alocação de bits por sensibilidade, e ele **perdeu** para o GPTQ corrigido. Propusemos então o GPTQ+, que calibra cada camada com as ativações do modelo já quantizado e ordena as colunas pela sua importância. Ele reduziu a perda a 3 bits em todos os modelos testados. Num deles, o Llama-3.2-3B, a retenção passou de 0,6% para 63%.
3. **Escala.** Levamos o GPTQ+ a modelos que não cabem na máquina: o Qwen2.5-32B (65 GB) e o Qwen2.5-72B (145 GB). Para isso, escrevemos uma quantização e uma avaliação por streaming, que processam uma camada de cada vez e ficam bit a bit idênticas ao caminho convencional.

Há um compromisso que atravessa os três atos: **decidir antes de ver**. Seguindo o falseacionismo de Popper [POPPER, 1959] e a estrutura metodológica de Severino [SEVERINO, 2017], cada hipótese foi escrita com a sua regra de refutação e congelada no controle de versão antes da execução que a testaria. Ao todo foram mais de uma dezena de versões e emendas do protocolo, cada uma registrada antes do resultado que poderia afetar. O preço dessa disciplina aparece no placar. Das oito hipóteses testadas, três foram corroboradas, quatro refutadas e uma ficou inconclusiva. Entre as refutadas estão a do nosso próprio método e a de que o 72B comprimido reteria 90% da sua qualidade. Esse é o ponto: um resultado que não poderia ter dado errado não diz nada.

As contribuições deste trabalho são:
1. **Uma medida da fronteira da borda para LLMs densos de 0,6B a 72B** numa máquina de 24 GB. Ela mostra que o limite efetivo é o espaço de trabalho da GPU (19,07 GB), não a memória nominal. Mostra também que a diferença entre "roda" e "não roda" pode ser de centenas de megabytes.
2. **A comparação, com a mesma qualidade, entre um modelo grande comprimido e um modelo médio completo.** O 72B a 3,5 bits por peso iguala o 32B em `bfloat16` com menos da metade da memória. O 32B a 3 bits é o único dessa família que roda de fato (18 tokens/s).
3. **O GPTQ+**, com ganho corroborado em todos os modelos de teste e também na escala de 72B.
4. **O diagnóstico e a correção do colapso numérico do GPTQ no `mlx-lm`**, além de implementações de quantização e avaliação por streaming idênticas bit a bit ao caminho original, que permitem estudar em 24 GB modelos de até 145 GB.
5. **Um estudo inteiramente pré-registrado, com resultados negativos relatados**, e com código, protocolos, NLL por janela e checksums públicos.

O texto segue assim:
- A Seção 2 situa o trabalho na literatura de quantização e de inferência em memória unificada.
- A Seção 3 descreve a máquina, os modelos, as métricas e o protocolo.
- A Seção 4 apresenta os resultados nos três atos.
- A Seção 5 discute o que eles significam para quem precisa escolher um modelo para a borda.
- A Seção 6 conclui e aponta os próximos passos, entre eles a quantização vetorial a 2 bits.

---

## 2. Referencial teórico e trabalhos relacionados *(esboço)*
- **2.1 Inferência limitada pela memória:** por que bits por peso viram tokens por segundo. O papel da largura de banda e da memória unificada [GHOLAMI et al., 2022; BENAZIR; LIN, 2026; CHAI et al., 2025].
- **2.2 Quantização pós-treino só de pesos:**
  - RTN, GPTQ, AWQ, DWQ e K-quants com `imatrix`;
  - formatos afins com grupo (escala e viés em bf16: o custo real de "4 bits" é 4,5 bits/peso com grupo 64).
  - Reaproveitar a §2.1 do `manuscrito.md`.
- **2.3 Abaixo de 3 bits:**
  - rotação de incoerência (QuIP, QuIP#, QuaRot, SpinQuant) [REF];
  - quantização vetorial e em treliça (AQLM, PV-Tuning, QTIP, GPTVQ) [REF];
  - por que métodos escalares colapsam (o passo da grade a 2 bits é ~1,6σ).
- **2.4 LLMs em Apple Silicon:** os estudos de ambientes de execução e a lacuna que deixam [RAJESH et al., 2025; JAVAT; KAZAKOV, 2026; BARRIOS, 2026]. Reaproveitar a §2.2 do `manuscrito.md`.
- **2.5 Pré-registro em aprendizado de máquina:** graus de liberdade do pesquisador; Popper e Severino.

## 3. Metodologia *(esboço)*
- **3.1 Máquina e software:**
  - M5 Pro, 24 GB (25,77 GB decimais), limite recomendado da GPU de 19,07 GB;
  - versões do MLX, do `mlx-lm` e do llama.cpp. [CONFERIR versões nas linhas do CSV]
- **3.2 Modelos:**
  - laboratório: Qwen3-0,6B/1,7B/4B, SmolLM3-3B, Llama-3.2-3B e Qwen2.5-0,5B/1,5B/3B;
  - escala: Qwen2.5-32B e 72B (base).
  - Tabela 1 (reaproveitar `tabela1_grade_modelos`, acrescentar os grandes).
- **3.3 Métricas:**
  - Q = PPL_fp/PPL_q;
  - ΔNLL com IC95% por bootstrap pareado (10 000 reamostragens, semente 0);
  - janelas de 2048 tokens do WikiText-2 (todas nos pequenos, 48 nos grandes);
  - zero-shot nos pequenos;
  - velocidade: 512 tokens de prompt, 128 gerados, 5 rodadas;
  - memória: pico MLX, disponível mínimo e swap.
- **3.4 Protocolo pré-registrado:** linha do tempo v1 → v4.5 (figura nova). As hipóteses H1–H10 numa tabela única com a regra de refutação.
- **3.5 Engenharia de memória:**
  - quantização camada a camada (`gptq_camada`);
  - streaming (`gptq_stream`, `avaliar_stream`);
  - travas de memória;
  - as emendas v4.3.1–v4.3.3;
  - testes bit a bit.
  - Uma figura do pipeline por streaming.
- **3.6 GPTQ+:** descrição formal (calibração sequencial, *act-order* com grupos estáticos) e o pseudocódigo.

## 4. Resultados *(esboço)*
- **4.1 Ato 1, o laboratório:**
  - H1 (inconclusiva), H2 (refutada), H3 e H4 (corroboradas);
  - o colapso NaN do GPTQ (P1, P2);
  - MLX contra llama.cpp (P8; "Q2_K não é 2 bits").
  - Tabelas 2–4 e Figuras 1–4 já existentes, a condensar.
- **4.2 Ato 2, os métodos:**
  - o SGQ refutado (H5, H6) e por quê;
  - o GPTQ+ corroborado (H8). Tabela nova: base contra seqact nos 7 modelos.
- **4.3 Ato 3, a escala:**
  - 72B: H7 refutada; GPTQ+ contra base na mesma escala;
  - **Tabela central:** 72B 3b, 32B bf16, 32B 4b e 32B 3b, com tamanho, PPL, Q, ΔNLL e "roda?";
  - **Figura central:** qualidade absoluta (PPL) contra memória, com a linha vertical do limite da GPU em 19,07 GB e a região "roda".
- **4.4 O que roda de fato:**
  - velocidade do 32B 3b;
  - a falha de memória do 32B 4b;
  - **[PENDENTE]** E1 (embedding fora da GPU), E3 (curva por SSD), E4c (32B GPTQ+R 3b) e E6c (32B misto).
- **4.5 [PENDENTE] Rotação, 2 bits e precisão mista:** H9, E5, E6 e H10 (adendo v4.5/v4.5.1).

## 5. Discussão *(esboço)*
- **Grande comprimido ou médio completo?** Com a mesma memória, o grande comprimido vence (72B 3b ≈ 32B bf16 com menos da metade da memória). Com a memória da borda, nenhum dos dois cabe, e a decisão vira 32B 3b contra 32B 4b. Recomendação prática por orçamento de memória.
- **A escala não protege da quantização:** o Q não cresce com o tamanho na família Qwen2.5 a 3 bits (observação, com a ressalva das janelas).
- **Bits reais contra nominais:** a contabilidade correta muda as conclusões (Q2_K; "2 bits" = 2,5 bits/peso).
- **O valor dos resultados negativos e do pré-registro.**
- **Ameaças à validade:** delimitacao.md §6.

## 6. Conclusão e trabalhos futuros *(esboço)*
- Retomar a pergunta do título com a resposta em uma frase.
- **Trabalhos futuros:**
  - quantização vetorial a ~2 bits/peso com kernel Metal (`protocolo-v4.5.md` §10);
  - modelos MoE com streaming de especialistas;
  - cache KV quantizado em contexto longo;
  - contribuição *upstream* da correção fp32 ao `mlx-lm`.

## Referências
ABNT NBR 6023, a partir de `literatura/referencias.bib`. A incluir: QuIP, QuIP#, QuaRot, SpinQuant, AQLM, PV-Tuning, QTIP, GPTVQ, OmniQuant e EfficientQAT [REF].
