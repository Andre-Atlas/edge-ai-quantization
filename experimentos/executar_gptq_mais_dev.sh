#!/bin/zsh
# v4.3 secao 2: escolha da configuracao do GPTQ+ nos modelos de desenvolvimento.
cd "$(dirname "$0")/.." || exit 1
LOG=experimentos/logs/gptq-mais-dev.log
for M in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B; do
  for C in seq act seqact; do
    echo "== $(date) $M $C" >> $LOG
    caffeinate -i -s .venv/bin/python experimentos/gptq_mais.py --modelo $M --config $C --papel dev >> $LOG 2>&1 || echo "!! falhou $M $C" >> $LOG
  done
done
echo "== $(date) FIM dev" >> $LOG
