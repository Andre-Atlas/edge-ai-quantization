# Edge AI & Quantization

Repositório de pesquisa para um artigo científico sobre **Edge AI e quantização**: estudo experimental comparativo de quantização pós-treino (RTN, GPTQ, AWQ, DWQ e K-quants) de pequenos LLMs (0,6–4B) em um dispositivo de borda real, um MacBook Pro Apple M5 Pro com 24 GB de memória unificada. Eixos: qualidade × memória × velocidade, de 8 a 2 bits. Hipóteses falseáveis H1–H4 com critérios fixados antes dos resultados. Extensão (protocolo v4): um método próprio (SGQ, H5–H6), um GPTQ melhorado (GPTQ+, H8) e a quantização por streaming de modelos que não cabem na máquina (Qwen2.5-32B e **Qwen2.5-72B**, H7), para ver se um modelo grande comprimido fica competitivo com a versão completa.

## Onde está cada coisa

| Para saber… | Leia |
|---|---|
| O que cada etapa constitui, o que foi feito e o que falta | [`metodologia/processo.md`](metodologia/processo.md) |
| As regras de decisão (pré-registro) | [`metodologia/protocolo.md`](metodologia/protocolo.md) (v1, tag `protocolo-v1`), [`metodologia/protocolo-v2.md`](metodologia/protocolo-v2.md) (v2, tag `protocolo-v2`) [`metodologia/protocolo-v3.md`](metodologia/protocolo-v3.md) (v3, tag `protocolo-v3`) e [`metodologia/protocolo-v4.md`](metodologia/protocolo-v4.md) (v4, tag `protocolo-v4`), com os adendos [`v4.1`](metodologia/protocolo-v4.1.md), [`v4.2`](metodologia/protocolo-v4.2.md) e [`v4.3`](metodologia/protocolo-v4.3.md) (tags `protocolo-v4.1`, `protocolo-v4.3` a `protocolo-v4.3.3`) |
| Cada passo da execução da matriz, com o raciocínio, as decisões e os erros | [`metodologia/caderno-de-laboratorio.md`](metodologia/caderno-de-laboratorio.md) |
| A lógica do código de quantização, as alterações e as validações | [`experimentos/LOGICA-QUANTIZACAO.md`](experimentos/LOGICA-QUANTIZACAO.md) |
| Como rodar o pipeline e o incidente de memória de 22/10 | [`experimentos/README.md`](experimentos/README.md) |
| A vertente, a lacuna e as hipóteses em linguagem simples | [`metodologia/vertente.md`](metodologia/vertente.md) |
| O manuscrito científico completo, tabelas e figuras | [`artigo/manuscrito.md`](artigo/manuscrito.md) |
| As 27 fichas de leitura estruturadas (Severino + Popper) | [`literatura/fichas/README.md`](literatura/fichas/README.md) |

## Estado (23/11/2026)

| Etapa | Estado |
|---|---|
| 0. Ambiente e piloto | ✅ |
| 1. Protocolo | ✅ v1, v2, v3, v4 (+ v4.1, v4.2, v4.3 e emendas v4.3.1–v4.3.3) |
| 2. Pipeline robusto | ✅ (`testes.py` 8/8 e `testes_v3.py` 25/25) |
| 3. llama.cpp (K-quants) | ✅ qualidade e velocidade dos 5 modelos |
| 4. Matriz completa | ✅ execução concluída em 26/10 (59 válidos, 9 inválidos por NaN; velocidade medida em 2 rodadas) |
| 4b. Extensão v3 (Bloco 1) | ✅ Bloco 1 concluído em 10/11 (10/10 jobs `gptq_fp32` 4b e 3b nos 5 modelos da v2 com 0 `NaN`); Bloco 2 (4 modelos novos) opcional |
| 5. Análise das hipóteses | ✅ fechada para `v2` (`hipoteses.json`: **H4 corroborada**) e para `v3` Bloco 1 (`hipoteses-v3.json`: **H3 corroborada**, **H2 refutada**, **H4 corroborada**, **H1 4/5 pontual / inconclusiva com $\sigma_{\text{cal}}$**) |
| 8. Método próprio (SGQ) | ✅ 22/11: **H5 e H6 refutadas** (`resultados/sgq-teste/veredito.md`) |
| 8b. GPTQ+ (sequencial + act-order) | ✅ 22/11: **H8 corroborada** em 3/3 modelos de teste (`resultados/gptq-mais/veredito.md`) |
| 9. Modelo denso de ~70B | ✅ 23/11: Qwen2.5-72B a 3,5 bits/peso, GPTQ+ Q 0,739 e GPTQ-fp32 Q 0,729; **H7 refutada** (`resultados/etapa9/veredito-72b.md`) |
| 6. Painel (GitHub Pages) | ✅ atualizado em 10/11 com a matriz v2, K-quants e os 10 jobs de `gptq_fp32` do Bloco 1 (`site/data/resultados.json`, 89 linhas) |
| 7. Literatura e redação | ✅ 27 fichas de leitura (`literatura/fichas/`), 5 tabelas Markdown/LaTeX (`artigo/tabelas/`), 4 figuras SVG (`artigo/figuras/`) e manuscrito completo (`artigo/manuscrito.md`) |

Achados principais:
1. O GPTQ padrão do `mlx-lm 0.32.2` produz modelos inválidos (perplexidade `NaN`) em todos os modelos de 3–4B e larguras testadas, por arredondamento em `bfloat16` da Hessiana ($X^\top X$ perde semidefinição positiva nas camadas finais); corrigido em `gptq_fp32` (`--hessiana fp32`), que completou os 10 jobs de 4 e 3 bits nos 5 modelos com **0 `NaN`** e elevou a retenção de 4 bits para $Q = 0,9631$ no `SmolLM3-3B` e $Q = 0,9582$ no `Qwen3-4B`.
2. **H4 corroborada** nos modelos de 3–4B ($E = 0,83\text{--}0,87 \ge 0,60$, aceleração de decodificação de $2,95\times\text{--}3,08\times$ para redução de tamanho de $3,54\times$).
3. No protocolo pré-registrado `v3` (após conclusão do Bloco 1 nos 5 modelos): **H3 corroborada** (degradação superlinear em NLL em 5/5 modelos e redução de perda $\ge 20\%$ em 3 bits sobre o RTN em 4/5 modelos: $-32,5\%$ a $-56,1\%$) e **H2 refutada** (ordem monotônica estrita $0,6\text{B} < 1,7\text{B} < 4\text{B}$ em apenas 1 de 6 células da família `Qwen3`). Para **H1**, 4 de 5 modelos (80%) atingem $Q \ge 0,95$ na estimativa pontual a 4 bits, ficando formalmente `inconclusiva` quando o IC 95% é alargado por $\pm 1,96\,\sigma_{\text{cal}}$.
4. Forte concordância entre retenção de perplexidade e retenção de acurácia zero-shot ($r = 0,9520$, $\rho = 0,9413$) e baixo ruído de semente de calibração no AWQ 4 bits ($\sigma_{\text{cal}}(Q) = 0,0065$).
5. **Etapa 8 (SGQ):** a alocação de bits guiada por sensibilidade (RTN, uma projeção por vez) perde do GPTQ-fp32 no mesmo tamanho e custa 2,3–2,4× mais tempo: **H5 e H6 refutadas**.
6. **GPTQ+** (calibração sequencial com as ativações do modelo já quantizado + *act-order* com grupos estáticos) reduz a perda a 3 bits em todos os modelos testados (**H8 corroborada**): Llama-3.2-3B $Q$ 0,006 → 0,632, Qwen2.5-1,5B 0,470 → 0,812, Qwen3-4B 0,875 → 0,888.
7. **Qwen2.5-72B** (145 GB em bf16) quantizado e avaliado por streaming nos 24 GB, a 3 bits com grupo 64 (3,5 bits/peso, ~30 GB). GPTQ+ $Q = 0,739$ (IC95% 0,686–0,791) e GPTQ-fp32 $Q = 0,729$: **H7 ($Q \ge 0,90$) refutada**. O GPTQ+ é melhor na mesma escala ($\Delta$NLL −0,0135, IC < 0). Em qualidade absoluta (exploratório), o 72B comprimido empata com o Qwen2.5-32B completo (~65 GB) ou o supera de leve.

## Estrutura

```
literatura/
  mapeamento.md            # trabalhos por categoria, com status de verificação (rodadas 1 e 2)
  referencias.bib          # BibTeX (27 entradas)
  matriz-de-sintese.csv    # matriz de síntese (ano, veículo, base, contribuição)
  analise-dos-artigos.md   # pontos relevantes, diferenças e uso no artigo
  fichas/                  # 27 fichas de leitura estruturadas (01 a 27) + README.md
metodologia/
  processo.md              # etapas: o que constitui, o que foi feito, o que falta
  protocolo.md             # protocolo v1 (congelado)
  protocolo-v2.md          # protocolo v2 (vigente): mudanças desde a v1
  protocolo-v3.md          # protocolo v3 (extensão pré-registrada)
  protocolo-v4*.md         # protocolo v4 (etapas 8 e 9) e adendos v4.1, v4.2, v4.3
  sgq-desenvolvimento.md   # plano e regra de congelamento do SGQ
  caderno-de-laboratorio.md# cronologia das fases 1 a 43, raciocínio, decisões e incidentes
  vertente.md, popper.md, severino.md, estrutura-do-artigo.md, ficha-modelo.md
experimentos/
  rodar.py, avaliar.py, matriz.py, matriz.json, matriz-v3.json, analise.py, analise_v3.py
  kquant.py, exportar_site.py, gerar_tabelas_artigo.py, testes.py, testes_v3.py
  gptq_camada.py, awq_liberar.py, dwq_sublote.py      # implementações de menor memória (gptq_camada.py: GPTQ+ com --sequencial --act-order)
  sgq.py, sgq_dev.py, sgq_teste.py, analise_sgq_teste.py   # etapa 8 (SGQ)
  gptq_mais.py, analise_gptq_mais.py                  # etapa 8b (GPTQ+, escolha e H8)
  gptq_stream.py, avaliar_stream.py, q_72b.py         # etapa 9 (quantização e avaliação por streaming)
  testes_v4.py, testes_v4b.py, testes_v4c.py          # regressões bit a bit das etapas 8 e 9
  testar_hessiana.py, medir_pico_quant.py, perfil_awq.py, comparar_gptq.py, analise_h3_nll.py
  *.sh                     # orquestração e vigilância da execução (incl. rodar_bloco1_v3.sh)
  LOGICA-QUANTIZACAO.md    # documentação técnica
  resultados/              # resultados.csv, hipoteses.json, nll/, kquant*.csv, pico-*.csv, h3_nll.*, backups/,
                           # sgq-dev/, sgq-teste/, gptq-mais/, etapa9/ (NLL por janela e vereditos das etapas 8 e 9)
site/                      # painel interativo (GitHub Pages)
artigo/
  manuscrito.md            # manuscrito científico completo em português (ABNT / Severino + Popper)
  tabelas/                 # 5 tabelas geradas por script (.md e .tex)
  figuras/                 # 4 figuras vetoriais (.svg) geradas por script
```

Fora do controle de versão (ver `.gitignore`): modelos quantizados (`experimentos/modelos/`), llama.cpp e GGUFs (`experimentos/ferramentas/`), logs (`experimentos/logs/`) e o ambiente (`.venv/`).

## Fundamentação metodológica
- **Karl Popper**, *A lógica da pesquisa científica*: hipóteses falseáveis, testes severos, corroboração provisória.
- **Antônio Joaquim Severino**, *Metodologia do Trabalho Científico*: estrutura principal do projeto e do texto (leitura em etapas, fichamento, projeto, artigo, ABNT).

Os arquivos em `metodologia/` sobre os dois autores são fichamentos em palavras próprias, escritos sem acesso aos livros: devem ser conferidos com a sua edição antes de citar.
