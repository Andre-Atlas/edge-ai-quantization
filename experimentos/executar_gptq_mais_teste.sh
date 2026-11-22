#!/bin/zsh
# v4.3 secao 3: H8 nos modelos de teste e familia Qwen2.5 (1,5B e 3B), com a configuracao escolhida ($1).
cd "$(dirname "$0")/.." || exit 1
C=$1
LOG=experimentos/logs/gptq-mais-teste.log
for M in Qwen/Qwen2.5-3B Qwen/Qwen3-4B meta-llama/Llama-3.2-3B HuggingFaceTB/SmolLM3-3B Qwen/Qwen2.5-1.5B; do
  P=teste; case $M in Qwen/Qwen2.5-*) P=familia;; esac
  if [ $P = familia ]; then
    echo "== $(date) $M base" >> $LOG
    caffeinate -i -s .venv/bin/python experimentos/gptq_mais.py --modelo $M --config base --papel $P >> $LOG 2>&1 || echo "!! falhou $M base" >> $LOG
  fi
  echo "== $(date) $M $C" >> $LOG
  caffeinate -i -s .venv/bin/python experimentos/gptq_mais.py --modelo $M --config $C --papel $P >> $LOG 2>&1 || echo "!! falhou $M $C" >> $LOG
done
.venv/bin/python experimentos/analise_gptq_mais.py --config $C >> $LOG 2>&1
echo "== $(date) FIM teste" >> $LOG
