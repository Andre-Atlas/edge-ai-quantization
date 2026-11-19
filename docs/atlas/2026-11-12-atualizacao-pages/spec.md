# Spec — Atualização do Painel GitHub Pages (`site/`) pós-Bloco 1 (`protocolo-v3`)

## Contexto e Problema
Após a conclusão integral do Bloco 1 da extensão `protocolo-v3` em 10/11/2026 (`10/10` configurações de `gptq_fp32` em 4 e 3 bits concluídas com 0 `NaN`, elevando os vereditos da v3 para **H3 Corroborada**, **H2 Refutada**, **H4 Corroborada** e **H1 4/5 pontual / inconclusiva com $\sigma_{\text{cal}}$**) e a publicação do manuscrito completo (`artigo/manuscrito.md`), o painel interativo em `site/` ainda exibe textos e dados parciais de 09/11/2026:
1. `experimentos/exportar_site.py` lê apenas `hipoteses.json` (vereditos `v2`), não exporta `hipoteses-v3.json`, não mescla as velocidades medidas dos K-quants (`kquant-velocidade.csv`) nem expõe `q_acc` (retenção zero-shot) e diagnósticos secundários formatados.
2. `site/index.html` e `site/app.js` afirmam que a extensão `v3` está "pausada com 1 de 52 configurações", que "só duas linhas dela existem", que "H1–H3 estão inconclusivas" e que ainda faltam benchmarks `lm-eval` ou réplicas de semente em `Pontos de melhoria`.
3. Nos gráficos de `site/app.js`, pontos `kquant` são rotulados genericamente como `K-quants 4b` em vez de `Q4_K_M`/`Q3_K_M`/`Q2_K`/`Q8_0`, e não exibem `Q_acc` no tooltip nem na tabela.

## Objetivos
1. Atualizar `experimentos/exportar_site.py` para:
   - Exportar tanto `hipoteses` (`hipoteses.json` da `v2`) quanto `hipoteses_v3` (`hipoteses-v3.json` do Bloco 1 da `v3`).
   - Mesclar as métricas de velocidade de `experimentos/resultados/kquant-velocidade.csv` (`prefill_tps`, `prefill_tps_dp`, `decode_tps`, `decode_tps_dp`) nas linhas `kquant` (usando chave `(modelo_curto, tipo)`), permitindo comparação direta com MLX nos gráficos de velocidade.
   - Calcular `q_acc` (`acc_media / acc_fp`) para as linhas com avaliação zero-shot.
2. Atualizar `site/index.html` para refletir o estado real em **12/11/2026** (Bloco 1 da `v3` concluído, manuscrito/fichas/tabelas publicados, vereditos `v2` vs. `v3` claros, e lista realista de próximos passos em `Pontos de melhoria`).
3. Atualizar `site/app.js` (e `site/style.css` se necessário) para:
   - Remover os avisos obsoletos ("extensão v3 pausada", "só duas linhas") e exibir o estado consolidado (`89` configurações válidas: 59 MLX v2 + 10 `gptq_fp32` v3 + 20 K-quants).
   - Exibir os cartões de hipóteses com **ambos os vereditos (`v2` congelado e `v3` Bloco 1)** e adicionar painel/resumo dos **diagnósticos secundários da Etapa 5** (concordância $Q \times Q_{\text{acc}}$ com $r=0,9520$, $\rho=0,9413$ e ruído de calibração $\sigma_{\text{cal}}=0,0065$, além da causa do `NaN` no GPTQ `bf16`).
   - Corrigir `rotulo(r)` para exibir `r.tipo` nos K-quants (`Q4_K_M`, `Q3_K_M`, etc.), exibir `acc_media` / `q_acc` nos tooltips e na tabela ordenável, e distinguir `GPTQ-bf16` vs. `GPTQ-fp32` com clareza.

## Critérios de Aceitação
- `.venv/bin/python experimentos/exportar_site.py` executa sem erros e gera `site/data/resultados.json` válido contendo `hipoteses`, `hipoteses_v3`, `q_acc` e velocidades preenchidas nos K-quants.
- Testes automatizados em `experimentos/testes_v3.py` cobrindo a nova lógica de `exportar_site.py` (mesclagem de `kquant-velocidade.csv`, cálculo de `q_acc` e presença de `hipoteses_v3`) passam 100%.
- Inspeção visual em navegador real (via subagente `browser` em servidor local ou verificação DOM/JS) confirma ausência de erros de console, renderização correta de todos os gráficos SVG, filtros, tabela e cartões H1–H4.
- Revisão de código (`code-reviewer`, `python-reviewer`, `design-director`, `a11y-architect`) aprovada antes do Gate 2 (`git commit` e `git push` para publicar no GitHub Pages).
