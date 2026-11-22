#!/bin/zsh
# Teste congelado do SGQ (v4.2): SGQ B3 e B35 + GPTQ-fp32 3 bits (tempo) nos tres modelos de teste. Sequencial, sem limite de horas.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOG=experimentos/logs/sgq-teste.log
mkdir -p experimentos/logs experimentos/resultados/sgq-teste experimentos/modelos/teste-sgq
for M in Qwen/Qwen3-4B meta-llama/Llama-3.2-3B HuggingFaceTB/SmolLM3-3B; do
  N=${M##*/}
  for B in 3.0 3.5; do
    echo "== $(date) SGQ $N B$B" >> $LOG
    caffeinate -i -s $PY experimentos/sgq_teste.py --modelo $M --orcamento-bits $B --rotulo teste >> $LOG 2>&1 || echo "!! falhou $N B$B" >> $LOG
  done
  D=experimentos/modelos/teste-sgq/$N-gptq3-tempo
  if [ ! -f experimentos/resultados/sgq-teste/gptq-tempo.csv ] || ! grep -q "^$M," experimentos/resultados/sgq-teste/gptq-tempo.csv; then
    echo "== $(date) GPTQ-fp32 3b (tempo) $N" >> $LOG
    T0=$(date +%s)
    caffeinate -i -s $PY experimentos/gptq_camada.py --model $M --mlx-path $D --bits 3 --group-size 64 --seed 0 --hessiana fp32 >> $LOG 2>&1 && {
      [ -f experimentos/resultados/sgq-teste/gptq-tempo.csv ] || echo "modelo,tempo_s" > experimentos/resultados/sgq-teste/gptq-tempo.csv
      echo "$M,$(( $(date +%s) - T0 ))" >> experimentos/resultados/sgq-teste/gptq-tempo.csv
      rm -rf $D
    }
  fi
done
echo "== $(date) FIM" >> $LOG
$PY experimentos/analise_sgq_teste.py >> $LOG 2>&1
