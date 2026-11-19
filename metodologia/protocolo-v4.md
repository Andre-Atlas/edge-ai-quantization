# Protocolo experimental — versão 4 (etapas 8 e 9: método próprio e modelo denso de ~70B)

> **Status: rascunho para pré-registro.** Vale como pré-registro só depois do commit com a tag `protocolo-v4`, **antes** de qualquer execução do método novo nos modelos de teste (seção 2.3) e antes do download do modelo grande. Não substitui a v1, a v2 nem a v3: os vereditos de H1–H4 ficam como estão. A v4 acrescenta duas etapas e três hipóteses (H5–H7).

## 1. Motivação

Os dados da v2 e do Bloco 1 da v3 mostram onde há espaço para melhorar (Qwen3-4B; Q = PPL do bf16 ÷ PPL quantizada):

| Bits | RTN | AWQ | GPTQ-fp32 |
|---|---|---|---|
| 4 | 0,942 | 0,932 | 0,958 |
| 3 | 0,652 | 0,807 | 0,875 |
| 2 | 0,001 | 0,170 | colapsa |

- Em 4 bits quase não há o que ganhar. A perda é superlinear abaixo de 4 bits (H3 corroborada).
- O GPTQ-fp32 é o melhor método medido em 3 bits, mas todas as camadas recebem o mesmo número de bits.
- Pergunta da v4: **dá para obter, com o mesmo tamanho em disco, menos perda alocando os bits conforme a sensibilidade medida de cada tensor?** E, se der, **esse método permite quantizar um modelo denso de ~70B, que não cabe nos 24 GB deste computador, mantendo uma qualidade competitiva com o bf16 do mesmo modelo?**

"Competitivo" significa **Q relativa ao bf16 do próprio modelo**, não comparação com outros modelos.

## 2. Etapa 8 — método próprio (SGQ: quantização guiada por sensibilidade)

### 2.1 Desenho (fixado antes de ver resultados do SGQ)
1. **Sensibilidade:** para cada grupo de tensores (projeções q, k, v, o, gate, up, down de cada bloco), medir o aumento de NLL na amostra de calibração (`calibration_v5`, **nunca** WikiText-2) quando só esse grupo é quantizado por RTN a 3 bits, com o resto em bf16.
2. **Alocação de bits:** escolher, para cada grupo, 3 ou 4 bits minimizando a soma das sensibilidades sob um orçamento de tamanho (guloso por sensibilidade por byte; empate pela ordem do bloco). Não se usa 2 bits (colapso em todos os métodos).
3. **Quantização:** compensação de erro do `gptq_camada.py --hessiana fp32` com os bits de cada grupo (`config.json` do mlx com sobrescrita por módulo).
4. **Pré-passo opcional estilo AWQ:** ablação decidida **só nos modelos de desenvolvimento**; o resultado entra congelado na tag.
5. **Orçamentos (tamanho em disco, medido):** B3 = tamanho do GPTQ-fp32 de 3 bits do mesmo modelo; B35 = ponto médio entre os tamanhos do GPTQ-fp32 de 3 e de 4 bits.

### 2.2 Verificações antes de usar o método
- **Regressão:** com todos os grupos em 4 bits (ou em 3), o SGQ reproduz o GPTQ-fp32 no Qwen3-0,6B: tensores idênticos e NLL por janela idênticas às de `resultados/nll/` (`comparar_gptq.py`).
- **Testes sintéticos** da alocação (orçamento respeitado, determinismo, monotonicidade) em `experimentos/testes_v4.py`.

### 2.3 Separação desenvolvimento × teste (contra overfitting)
| Papel | Modelos |
|---|---|
| Desenvolvimento (hiperparâmetros livres) | Qwen3-0,6B, Qwen3-1,7B |
| Teste (hiperparâmetros congelados na tag; uma execução por modelo e orçamento) | Llama-3.2-3B, Qwen3-4B, SmolLM3-3B |
| Externo opcional (se o Bloco 2 da v3 rodar) | Qwen2.5-0,5B/1,5B/3B, Llama-3.2-1B |

**Limitação declarada:** os resultados de referência (RTN, AWQ, GPTQ-fp32) dos modelos de teste já são conhecidos; o SGQ nunca foi executado neles antes da tag.

### 2.4 Hipóteses e regras de decisão
**H5 (qualidade).** Com o mesmo tamanho em disco, o SGQ perde menos que o GPTQ-fp32 de 3 bits.
- Por modelo de teste, no orçamento B3: ΔNLL pareado por janela (SGQ − GPTQ-fp32), bootstrap de 10 000 reamostragens, semente 0, as mesmas janelas de 2048 tokens da v2.
- *Sim*: IC95% de ΔNLL < 0 e redução relativa de L = 1 − Q ≥ 20%.
- *Contrário*: IC95% de ΔNLL ≥ 0 (não melhor).
- *Indeterminado*: demais casos.
- **Corroborada** se 3 de 3 modelos de teste forem *sim*. **Refutada** se ≥ 2 de 3 forem *contrários*. **Inconclusiva** nos demais casos.
- O orçamento B35 é reportado como secundário, sem veredito.

**H6 (custo).** O SGQ custa no máximo 1,5× o GPTQ-fp32 em tempo de parede de quantização (incluindo a medida de sensibilidade) e não eleva o pico de memória.
- Corroborada se valer nos 3 modelos de teste; refutada se falhar em ≥ 2; inconclusiva nos demais.
- Reporta-se também Q por hora de quantização. Os tempos de avaliação não entram.
- Tempos só valem com o Mac na tomada e sem repouso. Linhas com repouso são marcadas e excluídas.

## 3. Etapa 9 — modelo denso de ~70B

### 3.1 Alvo e escada de risco
| Passo | Modelo | Por que |
|---|---|---|
| 9a | Qwen2.5-32B (base) | A 4 bits cabe (~18 GB) e roda normalmente; valida o carregador sob demanda e o método em escala. |
| 9b (alvo) | **Qwen2.5-72B (base, denso)** | Mesma família dos Qwen2.5-0,5B/1,5B/3B; sem acesso restrito. Licença a conferir na página do modelo antes do download. |
| Reserva | Llama-3.1-70B (base) | Só se o alvo falhar por motivo técnico; exige acesso concedido no Hugging Face. |

Dimensões (camadas, largura, tamanho intermediário) e tamanho em bf16 (~145 GB) são **lidos do `config.json` e registrados antes de baixar**. Disco livre em 19/11: 412 GB.

### 3.2 O que não cabe e como se mede
- O modelo quantizado (~30–33 GB a 3,25–3,5 bits por peso) **não cabe na RAM de 24 GB**. Não há geração interativa nem medida de velocidade; a H4 não se aplica.
- **Quantização:** camada a camada, lendo os pesos do disco por bloco (carregador sob demanda a escrever). Hessianas em fp32; pico de memória-alvo ≤ 16 GB.
- **Avaliação por streaming:** todas as janelas passam por uma camada, depois carrega-se a próxima. O bf16 de referência é avaliado do mesmo modo.
- **Amostra no 72B:** as primeiras 48 janelas de 2048 tokens do WikiText-2 (teste), idênticas no bf16 e no quantizado; IC por bootstrap pareado. Se o tempo permitir, o conjunto completo é reportado como secundário.
- **Não avaliado no 72B:** acurácia zero-shot e velocidade. Declarado no artigo.

### 3.3 Validações antes do 72B
1. **Equivalência da avaliação por streaming:** no Qwen3-4B, PPL por streaming difere da avaliação padrão em < 0,1% (e NLL por janela idêntica no mesmo caminho de código).
2. **9a completo:** método, carregador e avaliação funcionando no 32B, com Q e tempo medidos.
3. **Portão de custo:** se o tempo medido no 32B extrapolar para > 36 h de quantização no 72B, ou se o pico de memória passar de 16 GB, o 72B é cancelado e a decisão é registrada.

### 3.4 Hipótese e regra de decisão
**H7 (competitividade em escala).** No Qwen2.5-72B, com tamanho médio ≤ 3,5 bits por peso, a Q do SGQ é ≥ 0,90.
- **Corroborada** se o limite inferior do IC95% de Q for ≥ 0,90. **Refutada** se o limite superior for < 0,90. **Inconclusiva** nos demais casos.
- Reportadas sem veredito: RTN de 4 e 3 bits no mesmo modelo e GPTQ-fp32 de 3 bits, se couber no tempo.
- O limiar 0,90 vem de uma faixa em que o GPTQ-fp32 ficou entre 0,83 e 0,88 a 3 bits e 0,96 a 4 bits nos modelos de 3–4B. Não é calibrado por resultado do 72B.

## 4. Cronograma e restrições
- **Execuções pesadas:** só de sexta 18h a segunda 22h, com o Mac na tomada. A trava de tomada do orquestrador ainda não foi implementada e deve existir antes da fila (lição do incidente de 30/10).
- **Etapa 8:** desenvolvimento e testes sintéticos em dias úteis; teste final em um fim de semana, até ~29/11.
- **9a:** fim de semana de 28/11. **9b:** 5–7/12 (estimativa de ~7 h de quantização, extrapolada do GPTQ-fp32 do Qwen3-4B, 939 s; **não medida**).
- **Data de corte:** se a etapa 9 não estiver concluída em 8/12/2026, o artigo sai sem ela, e o protocolo registra o que foi feito.
- **Artigo:** entrega até 18/12/2026; a redação segue em paralelo.

## 5. Ameaças à validade (acréscimos)
- N = 3 modelos de teste é pequeno; por isso a regra exige 3 de 3.
- Os modelos de teste já tiveram suas referências vistas; o SGQ não.
- A sensibilidade mede RTN a 3 bits, que pode não prever bem o efeito com compensação de erro.
- No 72B, a PPL em 48 janelas tem IC mais largo e não mede tarefas nem velocidade.
- Um único modelo grande (Qwen2.5-72B): não generaliza para MoE nem para outras famílias.
- Comparações de tempo dependem de energia estável.

## 6. Rastreabilidade
- Tag `protocolo-v4` antes de qualquer execução do SGQ nos modelos de teste e antes do download do 72B.
- Checksums SHA-256 dos scripts novos (`sgq.py`, `testes_v4.py`, carregador por streaming) em `experimentos/LOGICA-QUANTIZACAO.md`.
- Backups do `resultados.csv` antes de cada fila; novas colunas só acrescentam.
- Caderno: uma fase por passo, com motivo, decisão e incidente.
- Mudanças nas regras depois da tag viram versão nova (v4.1) e declaram o que já foi visto.
