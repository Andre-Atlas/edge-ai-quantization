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

## Decisões do autor
1. **Tipo (26/11/2026):** artigo original de pesquisa **experimental**, no formato **IMRaD**. A sequência é: pergunta e hipóteses → protocolo e equipamento → análises nas três escalas → discussão sobre o que roda em casa. O pré-registro é declarado como "estudo pré-registrado" (tags do Git e checksums), não como *Registered Report*.
2. **Foco (26/11/2026):** LLMs de grande escala, de fronteira ou próximos dela, num computador pessoal de 24 GB. A motivação é privacidade, controle dos dados, democratização e independência das assinaturas (ver `artigo/delimitacao.md` §0).
3. **Veículo (26/11/2026):** **revista**, com extensão típica de 15–25 páginas. Os modelos pequenos aparecem condensados, e o detalhe vai para o material suplementar no repositório.

4. **Normas (26/11/2026), enquanto não há revista escolhida:**
   - **Versão em português (a principal, escrita primeiro):** ABNT.
     - NBR 6022: estrutura do artigo em periódico (título, autoria, resumo e palavras-chave na língua do texto e em inglês, seções numeradas, referências).
     - NBR 6023: referências.
     - NBR 10520: citações no sistema autor-data, como (FRANTAR et al., 2023).
     - NBR 6024: numeração das seções. NBR 6028: resumo de 100 a 250 palavras.
   - **Versão em inglês (tradução no fim):** APA 7.ª edição, também autor-data, como (Frantar et al., 2023). A conversão das citações da ABNT é direta.
   - Quando a revista for escolhida, as normas dela substituem estas.

## Ainda em aberto
- Qual revista: define o modelo de formatação, o limite de páginas e a norma final.
