# Plano de Implementação — Atualização do GitHub Pages (`site/`)

## Tarefas com Tags de Lane

1. **Tarefa 1 `[core]` — Evoluir `experimentos/exportar_site.py` com testes TDD**
   - Escrever testes unitários em `experimentos/testes_v3.py` para validar:
     - Cálculo de `q_acc` (`acc_media / acc_fp`) e tratamento seguro quando `acc_fp` ou `acc_media` for ausente.
     - Mesclagem de `kquant-velocidade.csv` nas linhas `kquant` (`prefill_tps`, `decode_tps` e desvios-padrão).
     - Inclusão da chave `hipoteses_v3` no JSON exportado (quando `hipoteses-v3.json` existe).
   - Atualizar `experimentos/exportar_site.py` para implementar esses três pontos mantendo compatibilidade retroativa com campos existentes.
   - Regenerar `site/data/resultados.json`.

2. **Tarefa 2 `[design]` — Atualizar estrutura e textos de `site/index.html` e `site/style.css`**
   - Atualizar tabela "Estado do estudo" (data 12/11/2026, conclusão do Bloco 1 da v3 10/10 com `gptq_fp32`, vereditos v3 H2 Refutada / H3 Corroborada / H4 Corroborada / H1 4/5 pontual, manuscrito + 27 fichas concluídos).
   - Atualizar texto da métrica $Q$ e $Q_{\text{acc}}$ (acurácia zero-shot em 5 tarefas `lm-eval`).
   - Atualizar seção "4 · Hipóteses" (explicando v2 vs. v3 Bloco 1 e Diagnósticos da Etapa 5).
   - Atualizar seção "5 · Pontos de melhoria" (removendo itens já concluídos e mantendo lacunas reais: Bloco 2 N=9, W8A8/SmoothQuant, FP4, KV-cache, energia, PR upstream).
   - Ajustes finos de CSS em `site/style.css` se necessário para badges de versão (`v2`/`v3`) e cartões diagnósticos (mantendo acessibilidade AA e tema claro/escuro).

3. **Tarefa 3 `[design]` + `[core]` — Atualizar `site/app.js` para gráficos, rótulos e vereditos v3**
   - Atualizar `METODOS` e `rotulo(r)` para exibir `Q8_0`, `Q4_K_M`, `Q3_K_M`, `Q2_K` nos K-quants e `GPTQ (bf16)` / `GPTQ-fp32 (v3)` com clareza.
   - Exibir `acc_media` e `q_acc` em `tipPonto()` e incluir colunas de acurácia na `tabela()`.
   - Atualizar `hipoteses()` para priorizar o veredito mais recente (`hipoteses_v3` para H1–H3, `hipoteses` v2 para H4, exibindo de forma clara o comparativo `v2 → v3`) e renderizar um bloco de resumo dos diagnósticos secundários ($r = 0,9520$, $\rho = 0,9413$, $\sigma_{\text{cal}} = 0,0065$, causa do `NaN` no GPTQ `bf16`).
   - Atualizar `versoes()` e o banner de aviso para o estado consolidado atual sem hardcodes obsoletos.

4. **Tarefa 4 — Revisão e Verificação em Navegador (`verification-before-completion`)**
   - Rodar `.venv/bin/python experimentos/exportar_site.py` e `.venv/bin/python experimentos/testes_v3.py`.
   - Subir servidor HTTP local temporário em `site/` e verificar visualmente + console JS + interatividade com subagente `browser`.
   - Delegar revisão aos agentes `code-reviewer`, `python-reviewer`, `design-director` e `a11y-architect`.
   - Apresentar Gate 2 ao usuário via `ask_question` antes de `git commit` e `git push`.
