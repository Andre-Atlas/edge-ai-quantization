# Adendo v4.2 ao protocolo v4 (escrito em 22/11/2026, depois do desenvolvimento do SGQ e antes do teste congelado)

Motivo: no desenvolvimento (Qwen3-0,6B e 1,7B; Fases 30–32 do caderno), o SGQ ficou pior que o GPTQ-fp32 de 3 bits com o mesmo
tamanho em B3 e B35, com 16 e com 32 amostras. A etapa 9 foi pré-registrada assumindo o SGQ como método. Este adendo separa a etapa 9
do resultado da etapa 8.

1. **Etapa 8 (teste congelado):** roda como pré-registrado em v4/v4.1, com a configuração congelada (16 amostras, bits {2,3,4}, semente 0),
   nos três modelos de teste e nos orçamentos B3 e B35, uma execução por par. As regras de H5 e H6 não mudam. Nenhuma execução é repetida
   nem refeita com outros hiperparâmetros; resultado negativo é reportado como está. Script: `experimentos/sgq_teste.py`; veredito:
   `experimentos/analise_sgq_teste.py`.
2. **Referência de tempo para H6:** o GPTQ-fp32 de 3 bits é requantizado nos três modelos de teste, nas mesmas condições do SGQ
   (mesma máquina, Mac na tomada, sem repouso, Ollama fechado), porque os tempos antigos incluíam repouso. O modelo gerado serve só para o tempo.
3. **Limite de horas removido (decisão do usuário, 22/11/2026):** a restrição "execuções só de sexta 18h a segunda" não vale mais para a etapa 8.
   A trava de memória (piso de 2,5 GB) continua. Tempos de parede de linhas com repouso do sistema são marcados e excluídos de H6.
4. **Etapa 9:** o método usado no modelo grande passa a ser o **GPTQ-fp32** (o melhor método medido a 3 bits na v3), não o SGQ, salvo se
   o veredito de H5 for *corroborada*. H7 (Q ≥ 0,90 a ≤ 3,5 bits, IC95%) e o restante da etapa 9 ficam como na v4. A etapa 9 não é
   executada por este adendo; ela exige carregador por streaming e a validação no Qwen3-4B.
