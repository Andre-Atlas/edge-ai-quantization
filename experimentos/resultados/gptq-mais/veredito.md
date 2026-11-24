# GPTQ+ (v4.3)

| papel | modelo | config | Q (IC95%) | Q base | dNLL vs base (IC95%) | t quant (s) |
|---|---|---|---|---|---|---|
| dev | Qwen/Qwen3-0.6B | act | 0.55917 (0.55266–0.56565) | 0.52158 | -0.06957 (-0.07779–-0.06144) | 92 |
| dev | Qwen/Qwen3-0.6B | seq | 0.59968 (0.59324–0.60619) | 0.52158 | -0.13953 (-0.14618–-0.13269) | 91 |
| dev | Qwen/Qwen3-0.6B | seqact | 0.55674 (0.5503–0.56328) | 0.52158 | -0.06523 (-0.07465–-0.05562) | 97 |
| dev | Qwen/Qwen3-1.7B | act | 0.7941 (0.78656–0.80155) | 0.54351 | -0.37916 (-0.40374–-0.35673) | 306 |
| dev | Qwen/Qwen3-1.7B | seq | 0.56712 (0.55054–0.58309) | 0.54351 | -0.04253 (-0.06716–-0.01585) | 311 |
| dev | Qwen/Qwen3-1.7B | seqact | 0.83388 (0.82586–0.84168) | 0.54351 | -0.42804 (-0.45391–-0.4049) | 324 |
| familia | Qwen/Qwen2.5-1.5B | base | 0.46976 (0.46037–0.4795) | 0.46976 | 0.0 (0.0–0.0) | 361 |
| familia | Qwen/Qwen2.5-1.5B | seqact | 0.81169 (0.80706–0.81608) | 0.46976 | -0.54689 (-0.56639–-0.52733) | 401 |
| familia | Qwen/Qwen2.5-3B | base | 0.81003 (0.80399–0.8159) | 0.81003 | 0.0 (0.0–0.0) | 818 |
| familia | Qwen/Qwen2.5-3B | seqact | 0.83837 (0.83325–0.84336) | 0.81003 | -0.03439 (-0.03766–-0.03121) | 881 |
| teste | HuggingFaceTB/SmolLM3-3B | seqact | 0.85154 (0.84674–0.85608) | 0.83149 | -0.02382 (-0.02713–-0.02041) | 880 |
| teste | Qwen/Qwen3-4B | seqact | 0.88791 (0.88171–0.89404) | 0.87535 | -0.01425 (-0.02149–-0.00709) | 1041 |
| teste | meta-llama/Llama-3.2-3B | seqact | 0.63242 (0.56257–0.70069) | 0.00577 | -4.69628 (-5.11066–-4.23979) | 734 |

## Escolha (desenvolvimento)

ΔNLL médio contra a base: seq -0.09103, act -0.22437, seqact -0.24663
**Configuração escolhida: seqact**

## H8 (teste)

Classes: {'meta-llama/Llama-3.2-3B': 'sim', 'Qwen/Qwen3-4B': 'sim', 'HuggingFaceTB/SmolLM3-3B': 'sim'}
**H8: corroborada**
Qwen2.5-3B com ΔNLL < 0 (IC95%): True
**Portão do 72B: GPTQ+ (seqact)**
