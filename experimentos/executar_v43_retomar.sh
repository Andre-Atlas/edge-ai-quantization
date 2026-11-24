#!/bin/zsh
# Retoma a v4.3 depois da emenda v4.3.1: Qwen2.5-1,5B seqact, analise/portao, Qwen2.5-72B.
cd "$(dirname "$0")/.." || exit 1
LOG=experimentos/logs/gptq-mais-teste.log
echo "== $(date) Qwen/Qwen2.5-1.5B seqact (refeito, v4.3.1)" >> $LOG
caffeinate -i -s .venv/bin/python experimentos/gptq_mais.py --modelo Qwen/Qwen2.5-1.5B --config seqact --papel familia >> $LOG 2>&1 || echo "!! falhou 1.5B seqact" >> $LOG
.venv/bin/python experimentos/analise_gptq_mais.py --config seqact >> $LOG 2>&1
echo "== $(date) FIM teste" >> $LOG
if grep -q "Portão do 72B: GPTQ+" experimentos/resultados/gptq-mais/veredito.md; then A=seqact; B=base; else A=base; B=seqact; fi
echo "== $(date) portao: 72B com $A (opcional $B)" >> experimentos/logs/etapa9b.log
experimentos/executar_72b.sh $A $B
