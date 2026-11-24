#!/bin/zsh
# v4.3: confirmacao (H8 + familia Qwen2.5) -> portao -> Qwen2.5-72B com o metodo do portao (e o outro, se houver tempo).
cd "$(dirname "$0")/.." || exit 1
experimentos/executar_gptq_mais_teste.sh seqact
if grep -q "Portão do 72B: GPTQ+" experimentos/resultados/gptq-mais/veredito.md; then A=seqact; B=base; else A=base; B=seqact; fi
echo "== $(date) portao: 72B com $A (opcional $B)" >> experimentos/logs/etapa9b.log
experimentos/executar_72b.sh $A $B
