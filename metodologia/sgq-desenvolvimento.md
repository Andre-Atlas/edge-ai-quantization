# SGQ — plano de desenvolvimento (pré-declarado em 19/11/2026, antes de rodar)

Vale só para os modelos de desenvolvimento (Qwen3-0,6B e Qwen3-1,7B; protocolo-v4, seção 2.3). Todas as execuções entram em `experimentos/resultados/sgq-dev/sgq-dev.csv`; nenhuma é omitida.

**Rodada 1 (configuração padrão do código):** 16 amostras de sensibilidade, bits {2,3,4}, semente 0, orçamentos B3 (3,0 bits nominais) e B35 (3,5), nos dois modelos. Só perplexidade do WikiText-2.

**Variações permitidas depois da rodada 1** (hiperparâmetros livres; no máximo estas):
1. amostras de sensibilidade 32 (em vez de 16);
2. nenhuma outra variação sem novo registro aqui antes de rodar.

**Regra de congelamento:** escolher a configuração com a maior redução relativa de L = 1 − Q contra o GPTQ-fp32 de 3 bits em B3, na **menor** das reduções entre os dois modelos; empate (diferença < 2 pontos percentuais) decide o menor tempo de sensibilidade. A configuração escolhida e o motivo vão para o caderno e para o adendo antes de qualquer execução nos modelos de teste.

**Honestidade sobre o resultado:** se o SGQ não superar o GPTQ-fp32 nos modelos de desenvolvimento, isso é reportado e a H5 provavelmente fica refutada nos de teste; o desenvolvimento não será estendido além das variações acima para "salvar" o método.

## Congelamento (21/11/2026, depois da rodada 1 e da variação permitida)
Redução relativa de L contra o GPTQ-fp32 de 3 bits em B3 (negativa = SGQ pior):

| Configuração | Qwen3-0,6B | Qwen3-1,7B | Menor das duas |
|---|---|---|---|
| 16 amostras | −16,05% | −15,02% | −16,05% |
| 32 amostras | −16,32% | −11,63% | −16,32% |

Pela regra, vence a maior "menor das duas": 16 amostras (−16,05%), com diferença < 2 pontos percentuais para 32 amostras; o empate também favorece 16 amostras (sensibilidade 2× mais rápida). **Configuração congelada: 16 amostras, bits {2,3,4}, semente 0.** Nos dois modelos de desenvolvimento e nas duas configurações, o SGQ é pior que o GPTQ-fp32 no mesmo tamanho (IC95% do ΔNLL inteiro acima de zero). Conforme a seção "Honestidade sobre o resultado", o desenvolvimento não será estendido.

## Teste congelado (22/11/2026)
Tag `sgq-congelado` marca este commit: configuração fixa (16 amostras, bits {2,3,4}, semente 0), scripts `sgq_teste.py`, `analise_sgq_teste.py`, `executar_sgq_teste.sh` e adendo `protocolo-v4.2.md`. Só depois dela o SGQ roda nos modelos de teste.
