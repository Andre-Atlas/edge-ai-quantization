#!/bin/zsh
# Etapa 9a (v4.2): Qwen2.5-32B, GPTQ-fp32 3 bits por streaming; avalia bf16 e quantizado em 48 janelas (avaliar_stream.py).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOG=experimentos/logs/etapa9a.log
M=Qwen/Qwen2.5-32B
D=experimentos/modelos/etapa9/Qwen2.5-32B-gptq_fp32-3b-g64-s0
O=experimentos/resultados/etapa9
mkdir -p $O experimentos/modelos/etapa9
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-32B/snapshots/*)
echo "== $(date) quantizacao 32B" >> $LOG
[ -f $D/config.json ] || caffeinate -i -s $PY experimentos/gptq_stream.py --model $M --mlx-path $D --bits 3 --seed 0 --hessiana fp32 >> $LOG 2>&1 || { echo "!! quantizacao falhou" >> $LOG; exit 1; }
echo "== $(date) avaliacao bf16" >> $LOG
[ -f $O/Qwen2.5-32B-fp-48.npy ] || caffeinate -i -s $PY experimentos/avaliar_stream.py $SNAP --saida $O/Qwen2.5-32B-fp-48.npy --janelas 48 >> $LOG 2>&1
echo "== $(date) avaliacao quantizado" >> $LOG
[ -f $O/Qwen2.5-32B-gptq_fp32-3b-48.npy ] || caffeinate -i -s $PY experimentos/avaliar_stream.py $D --saida $O/Qwen2.5-32B-gptq_fp32-3b-48.npy --janelas 48 >> $LOG 2>&1
echo "== $(date) FIM 9a" >> $LOG
