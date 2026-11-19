# Adendo v4.1 ao protocolo v4 (feito antes de qualquer execução do SGQ)

> Corrige uma falha de desenho do `protocolo-v4.md` (tag `protocolo-v4`, commit `67ec78c`) achada ao escrever o código. Nenhum dado do SGQ existe ainda; nada foi visto. Vale como pré-registro com a tag `protocolo-v4.1`.

## O que estava errado
O v4 (seção 2.1) permitia 3 ou 4 bits por grupo e avaliava a H5 no orçamento B3 (o tamanho do GPTQ-fp32 de 3 bits). Com bits só em {3, 4}, a média nunca fica abaixo de 3: o único arranjo que cabe em B3 é **todos os grupos em 3 bits**, que é exatamente o GPTQ-fp32 de 3 bits. A H5 seria vazia (diferença nula por construção).

## O que muda
1. **Bits permitidos: {2, 3, 4}.** Os grupos pouco sensíveis podem descer a 2 bits para pagar a subida dos sensíveis a 4. O colapso de 2 bits observado vale para o modelo inteiro; a alocação só escolhe 2 bits onde a sensibilidade medida é baixa.
2. **Sensibilidade medida nas três larguras** (RTN a 2, 3 e 4 bits, um grupo por vez), com a perda regularizada para ser não crescente com os bits. A alocação é gulosa sobre o fecho convexo de cada grupo.
3. **Custo em bytes:** inclui escalas e vieses (bits + 32/grupo por peso). Orçamentos: B3 = projeções dos blocos com 3 bits nominais em todas; B35 = 3,5 bits nominais.
4. **Tamanho dos pesos fora do orçamento:** embedding a 6 bits (grupo 64) e, se não amarrado, `lm_head` a 4 bits, iguais nos métodos comparados.
5. **Sensibilidade na amostra de calibração** (16 amostras de 512 tokens, as primeiras da permutação com a semente), nunca em WikiText-2. Valor padrão do código; ajustável só nos modelos de desenvolvimento.
6. **H6 passa a medir o tempo de sensibilidade + quantização** contra o GPTQ-fp32 do mesmo modelo.

O resto do v4 (H5, H6, H7, separação desenvolvimento × teste, regras de decisão, etapa 9) não muda.

## Verificação já feita (modelo minúsculo, sem dados reais)
`experimentos/testes_v4.py`: 34 verificações, 0 falhas, incluindo a regressão (SGQ uniforme em 3 e 4 bits reproduz o `gptq_camada.py` fp32 tensor a tensor) e o formato dos bits mistos por módulo. **Pendente:** a mesma regressão no Qwen3-0,6B real e o teste de que o `mlx_lm.load` lê a config de bits por módulo.
