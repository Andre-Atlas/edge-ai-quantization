# Adendo v4.4 ao protocolo v4 (23/11/2026, 23h, antes de qualquer execução): Qwen2.5-32B com GPTQ+ a 4 bits

## 1. Motivação
O 72B a 3 bits (~30 GB) empata com o 32B bf16 (~65 GB) ou o supera de leve (Fase 43), mas nenhum dos dois roda interativamente nos 24 GB. A pergunta do usuário é qual modelo é melhor para a borda. O candidato que cabe é o Qwen2.5-32B a 4 bits. Este adendo mede quanto ele perde e se roda de fato na máquina.

## 2. Configuração (fixa)
- GPTQ+ (seqact: `--sequencial --act-order`), **4 bits**, grupo 64 (4,5 bits por peso), semente 0, Hessiana fp32, por streaming (`gptq_stream.py --retomar`).
- Embedding a 6 bits; `lm_head` (não amarrado) a 4 bits, em blocos de linhas (v4.3.2).
- Tamanho estimado: **18,6 GB**. O limite recomendado de memória da GPU nesta máquina é **19,07 GB** (`max_recommended_working_set_size`), e a RAM total é de 25,8 GB.

## 3. Medidas (exploratórias; sem hipótese nova)
1. **Qualidade:** NLL nas 48 janelas (`avaliar_stream.py`), com as mesmas janelas e o mesmo tokenizer da etapa 9. Medidas: Q contra o 32B bf16, com IC95% por bootstrap pareado (10 000, semente 0); ΔNLL contra o 32B bf16, o 72B GPTQ+ 3 bits e o 32B GPTQ-fp32 3 bits.
2. **Uso na máquina:** carregamento inteiro com `mlx_lm.load` e `avaliar.velocidade`: prompt de 512 tokens, 128 gerados, 1 aquecimento e 5 rodadas. As mesmas medidas do estudo: prefill e decodificação em tokens/s, pico MLX, memória disponível mínima e swap antes e depois. A mesma medida é feita no 32B GPTQ-fp32 3 bits já existente (14 GB), como referência.
   - Trava de 1,0 GB livres durante a medida de velocidade. Se abortar, o resultado registrado é "não roda sem pressão de memória com o sistema no estado atual", com a memória disponível anotada.
3. **Leitura, declarada antes:** é exploratória, sem veredito de hipótese.
   - Q ≥ 0,95 contra o bf16 e decodificação estável sem swap crescente → o 32B a 4 bits é o melhor modelo utilizável nos 24 GB desta família.
   - Caso contrário, isso é registrado como limite.

## 4. Janela
- Começa em 23/11 por volta das 23h e só pode rodar até **terça 24/11 06:00**. Às 06:00 a fila mata o processo, e as camadas já gravadas são retomadas na próxima janela (sexta 18h).
- Nenhuma outra execução roda em paralelo.
