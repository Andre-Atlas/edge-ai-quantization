# Modelos de linguagem de grande escala fora da nuvem: análise experimental da quantização pós-treino de LLMs de até 72 bilhões de parâmetros em um computador pessoal de 24 GB

*Rascunho v1, 26/11/2026 (revisto no mesmo dia: título e introdução recentrados no tema). Base: `artigo/delimitacao.md`. Substitui o eixo do `manuscrito.md` (10/11), cujo texto das etapas 1–5 será reaproveitado nas seções 3 e 4. Marcas: **[PENDENTE]** = depende do adendo v4.5; **[REF]** = referência a incluir no `.bib`; **[CONFERIR]** = número ou afirmação a checar antes da versão final. Normas: ABNT (NBR 6022, 6023, 10520, 6024, 6028); a versão em inglês usará APA 7.*

---

## Resumo
*(Escrever por último. Estrutura prevista, cerca de 250 palavras:)*
- **Contexto:** os modelos de linguagem mais capazes vivem em datacenters e chegam ao usuário por assinatura, com os seus dados saindo do dispositivo. Rodá-los localmente devolve privacidade, controle e autonomia, mas esbarra na memória.
- **Pergunta:** até que ponto modelos de grande escala, comprimidos por quantização pós-treino, mantêm a qualidade num computador pessoal de 24 GB, e o que de fato roda?
- **Método:** análise experimental pré-registrada de 0,6B a 72B parâmetros num MacBook Pro M5 Pro, medindo qualidade (IC95% por bootstrap pareado), memória e velocidade.
- **Resultados:** o 72B a 3,5 bits/peso iguala o 32B completo, mas retém só 74% da própria qualidade (H7 refutada). O 32B a 4 bits retém 94% e não roda por 0,4 GB. O 32B a 3 bits roda a 18 tok/s com 77%. O GPTQ+ reduz a perda a 3 bits (H8).
- **Conclusão:** a fronteira entre "cabe" e "não cabe" é estreita e mensurável. Hoje, um computador pessoal comum roda localmente um modelo de 32B com perda moderada, mas ainda não um de 72B.

---

## 1. Introdução

Os modelos de linguagem mais capazes de hoje não moram nos computadores de quem os usa. Eles rodam em datacenters, sobre GPUs com 80 GB de memória cada, e chegam às pessoas por meio de assinaturas mensais e interfaces de programação cobradas por uso. Cada pergunta feita a eles, com os seus documentos, códigos, contratos e dúvidas de saúde, deixa o dispositivo do usuário e passa a depender da política de um terceiro. A conveniência é real, mas o arranjo tem custos menos visíveis:
- **Privacidade:** o conteúdo sai da máquina.
- **Controle dos dados:** o que é guardado, por quanto tempo e para quê não é decisão do usuário.
- **Dependência:** o serviço pode mudar de preço, de regras ou de comportamento, ou deixar de existir.
- **Acesso:** depende de poder pagar a assinatura e de ter conexão.

Existe outro caminho. Uma parte crescente dos modelos de ponta é publicada com **pesos abertos**: qualquer pessoa pode baixá-los e executá-los no próprio equipamento, sem enviar um único dado para fora [REF: relatórios técnicos do Qwen2.5 e do Llama 3]. Rodar um modelo localmente devolve ao usuário a privacidade, o controle sobre os próprios dados e a liberdade em relação às assinaturas. Também abre o uso de IA a quem não pode pagar por ela, ou não pode depender de uma conexão [SHUVO et al., 2023; MENGHANI, 2023]. É uma questão de democratização, não só de engenharia.

O obstáculo é físico. Um modelo aberto de grande escala, como o Qwen2.5-72B, ocupa **145 GB** na sua forma original, em `bfloat16`. Isso equivale a duas GPUs de datacenter, ou a quase seis vezes a memória de um bom computador pessoal. Além disso, para gerar cada palavra o modelo precisa ler da memória **todos** os seus pesos: a velocidade é limitada pela memória, não pelo poder de cálculo [GHOLAMI et al., 2022; BENAZIR; LIN, 2026]. O que não cabe na memória não roda, ou roda tão devagar que deixa de ser útil.

A ferramenta que torna a ideia plausível é a **quantização pós-treino**: representar cada peso com 4, 3 ou 2 bits, em vez de 16, sem treinar o modelo de novo. Na teoria, isso divide o tamanho por quatro ou mais. Há uma família madura de métodos para isso, entre eles RTN, GPTQ [FRANTAR et al., 2023], AWQ [LIN et al., 2024], DWQ [MLX TEAM, 2026] e os K-quants do llama.cpp [KAWRAKOW, 2023]. Quase toda essa literatura, porém, foi produzida e avaliada no próprio ambiente que se quer evitar: GPUs de datacenter, com memória dedicada e folgada. Os estudos recentes em computadores pessoais com Apple Silicon comparam sobretudo ambientes de execução, com a quantização fixa em "4 bits", e raramente passam de modelos pequenos [RAJESH et al., 2025; JAVAT; KAZAKOV, 2026; BARRIOS, 2026]. A pergunta que interessa a quem quer autonomia continua sem resposta medida:

> **Até que ponto modelos de linguagem de grande escala, comprimidos por quantização pós-treino, mantêm a sua qualidade num computador pessoal com pouca memória, e o que, desses modelos, de fato roda nele?**

Este artigo responde a essa pergunta com medidas, num único equipamento de consumo: um MacBook Pro com chip M5 Pro e **24 GB** de memória unificada, uma fração da memória que o estado da arte usa. A análise percorre três escalas:
1. **Modelos pequenos (0,6 a 4 bilhões de parâmetros).** Comparamos cinco métodos de quantização de 8 a 2 bits, em mais de cem configurações. Medimos o quanto cada um retém da qualidade, quanto ocupa e quão rápido gera texto. É o laboratório onde os métodos foram validados antes de ir para a escala.
2. **Os métodos.** Testamos um método próprio de alocação de bits, que perdeu para o GPTQ, e propusemos o **GPTQ+**, que reduziu a perda a 3 bits em todos os modelos testados.
3. **Modelos de grande escala (32 e 72 bilhões de parâmetros),** que não cabem na máquina na forma original. Para quantizá-los e avaliá-los dentro de 24 GB, escrevemos um processamento por streaming, uma camada de cada vez, bit a bit idêntico ao convencional.

Os resultados desenham uma fronteira mais estreita do que o otimismo sugere:
- **72B a 3 bits (~30 GB):** prevê o texto com a mesma precisão do modelo de 32B completo (65 GB), mas retém só 74% da sua própria qualidade e não roda na máquina.
- **32B a 4 bits:** retém 94% e fica de fora por **menos de meio gigabyte**. O limite efetivo não é a memória anunciada de 24 GB, mas os 19 GB que o sistema concede à GPU.
- **32B a 3 bits:** o maior modelo que roda de fato, a 18 tokens (fragmentos de palavra) por segundo, com 77% da qualidade.

Medir essa fronteira com precisão é o que permite dizer, com honestidade, o que um usuário comum já pode ter em casa e o que ainda depende da nuvem.

Para que essas medidas mereçam confiança, adotamos um compromisso: **decidir antes de ver**. Seguindo o falseacionismo de Popper [POPPER, 1959] e a estrutura metodológica de Severino [SEVERINO, 2017], cada hipótese foi escrita com a sua regra de refutação e congelada no controle de versão antes da execução que a testaria. Ao todo, mais de uma dezena de versões e emendas do protocolo, cada uma registrada antes do resultado que poderia afetar. Das oito hipóteses testadas, três foram corroboradas, quatro refutadas e uma ficou inconclusiva. Entre as refutadas estão a do nosso próprio método e a de que o 72B comprimido reteria 90% da sua qualidade.

As contribuições deste trabalho são, sobretudo, analíticas:
1. **Uma medida da fronteira de memória para executar localmente LLMs densos de 0,6B a 72B num computador pessoal de 24 GB**, com qualidade, memória e velocidade na mesma máquina. Ela identifica o limite efetivo (o espaço de trabalho da GPU, 19,07 GB) e mostra que a diferença entre "roda" e "não roda" pode ser de centenas de megabytes.
2. **A comparação entre um modelo grande comprimido e um modelo médio completo com a mesma qualidade**, e entre os tamanhos e números de bits que de fato cabem. Disso sai uma recomendação prática por orçamento de memória.
3. **Uma análise do regime abaixo de 4 bits:** onde a qualidade colapsa, por que, e o quanto os métodos com calibração adiam o colapso. Inclui o GPTQ+, com ganho corroborado em todos os modelos de teste e na escala de 72B.
4. **O diagnóstico de um colapso numérico no GPTQ da biblioteca de referência para Apple Silicon (`mlx-lm`)**, e as ferramentas de quantização e avaliação por streaming que permitem analisar, em 24 GB, modelos de até 145 GB.
5. **Um estudo inteiramente pré-registrado e reprodutível**, com resultados negativos relatados e com código, protocolos e medidas por janela públicos.

O texto segue assim:
- A Seção 2 situa o trabalho na literatura de quantização e de inferência local.
- A Seção 3 descreve o equipamento, os modelos, as métricas e o protocolo.
- A Seção 4 apresenta as análises nas três escalas.
- A Seção 5 discute o que elas significam para quem quer rodar um modelo de grande escala sem depender da nuvem.
- A Seção 6 conclui e aponta os próximos passos.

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
- **O que já se pode ter em casa, e a que custo:** traduzir os resultados para quem quer privacidade, controle dos dados e independência de assinaturas.
  - Até ~14 GB: 32B a 3 bits, retenção de 77%, 18 tok/s.
  - O que exige 19 GB ou mais e ainda depende da nuvem ou de máquinas maiores.
  - Ressalva: a qualidade medida é por perplexidade; os serviços comerciais não são comparados diretamente.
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
