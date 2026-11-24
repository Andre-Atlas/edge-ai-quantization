#!/bin/zsh
# Adendo v4.4: Qwen2.5-32B GPTQ+ (seqact) 4 bits por streaming, avaliacao (48 janelas), velocidade carregado inteiro.
# Nada roda depois de terca 24/11 06:00: um vigia mata a fila nessa hora (as camadas gravadas sao retomadas depois).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOG=experimentos/logs/etapa9c.log
M=Qwen/Qwen2.5-32B
D=experimentos/modelos/etapa9/Qwen2.5-32B-seqact-4b-g64-s0
O=experimentos/resultados/etapa9
LIMITE=$(date -j -f "%Y-%m-%d %H:%M" "2026-11-24 06:00" +%s)
( while (( $(date +%s) < LIMITE )); do sleep 30; done
  echo "== $(date) LIMITE 06:00: fila interrompida" >> $LOG
  pkill -f "gptq_stream.py --model $M" ; pkill -f "avaliar_stream.py $D"; pkill -f "velocidade_32b.py"; pkill -f executar_32b_4b.sh ) &
VIGIA=$!
tempo_ok() { (( $(date +%s) + $1 < LIMITE )); }
echo "== $(date) quantizacao 32B seqact 4 bits" >> $LOG
for T in 1 2 3 4; do
  [ -f $D/config.json ] && break
  caffeinate -i -s $PY experimentos/gptq_stream.py --model $M --mlx-path $D --bits 4 --seed 0 --hessiana fp32 --sequencial --act-order --retomar --piso-gb 2.5 >> $LOG 2>&1 && break
  echo "!! tentativa $T da quantizacao falhou; retomando" >> $LOG
done
[ -f $D/config.json ] || { echo "!! quantizacao falhou" >> $LOG; kill $VIGIA; exit 1; }
du -sh $D >> $LOG
echo "== $(date) avaliacao 32B seqact 4 bits" >> $LOG
[ -f $O/Qwen2.5-32B-seqact-4b-48.npy ] || caffeinate -i -s $PY experimentos/avaliar_stream.py $D --saida $O/Qwen2.5-32B-seqact-4b-48.npy --janelas 48 >> $LOG 2>&1
$PY experimentos/q_32b4.py >> $LOG 2>&1
echo "== $(date) MARCO qualidade 32B 4 bits" >> $LOG
if tempo_ok 1200; then
  echo "== $(date) velocidade 32B seqact 4 bits" >> $LOG
  caffeinate -i -s $PY experimentos/velocidade_32b.py $D --saida $O/velocidade-32b-seqact-4b.json --piso-gb 1.0 >> $LOG 2>&1 || echo "!! velocidade 4 bits abortada/falhou" >> $LOG
fi
if tempo_ok 900; then
  echo "== $(date) velocidade 32B GPTQ-fp32 3 bits (referencia)" >> $LOG
  caffeinate -i -s $PY experimentos/velocidade_32b.py experimentos/modelos/etapa9/Qwen2.5-32B-gptq_fp32-3b-g64-s0 --saida $O/velocidade-32b-gptq_fp32-3b.json --piso-gb 1.0 >> $LOG 2>&1 || echo "!! velocidade 3 bits abortada/falhou" >> $LOG
fi
$PY experimentos/q_32b4.py >> $LOG 2>&1
echo "== $(date) FIM 32B 4 bits" >> $LOG
kill $VIGIA
