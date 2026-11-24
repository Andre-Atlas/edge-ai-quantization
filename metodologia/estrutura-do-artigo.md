# Estrutura proposta do artigo (Severino + Popper)

Rascunho para discussão; o tipo de artigo (revisão sistemática/narrativa × experimental) ainda precisa ser decidido.

| Seção | Conteúdo | Base metodológica |
|---|---|---|
| Título e resumo | Tema, objetivo, método, resultado, palavras-chave | Severino (resumo) |
| 1. Introdução | Contexto (IA na borda, restrições de memória/energia/latência), **problema**, **hipótese falseável**, objetivos geral/específicos, justificativa, estrutura do texto | Severino (projeto) + Popper |
| 2. Referencial teórico / estado da arte | Taxonomia de *Efficient DL*; quantização (PTQ, QAT, bit-width, simétrica/assimétrica); LLMs na borda; TinyML; lacunas | Mapeamento em `literatura/` |
| 3. Metodologia | Tipo de pesquisa, bases, strings de busca, critérios de inclusão/exclusão; se experimental: modelos, datasets, hardware, métricas e **critério de refutação definidos a priori** | Severino + Popper |
| 4. Resultados e discussão | Síntese comparativa; corroboração ou refutação da hipótese; limites | Popper |
| 5. Conclusão | Retoma problema e objetivos; contribuições; trabalhos futuros (já registrado: quantização vetorial a ~2 bits/peso com kernel Metal — `protocolo-v4.5.md` §10) | Severino |
| Referências | ABNT NBR 6023 (a partir do `.bib`) | Severino |

## Perguntas em aberto para o autor
1. Artigo de **revisão** ou **experimental** (benchmark de quantização em hardware real)?
2. Foco: visão computacional, LLMs/SLMs na borda, ou MCUs/TinyML?
3. Idioma (pt-BR ou inglês) e veículo-alvo (define template e normas).
