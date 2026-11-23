#!/bin/zsh
# v4.3 secao 4: Qwen2.5-72B. $1 = metodo principal (seq|act|seqact|base), $2 = outro metodo opcional (ou vazio).
# Ensaio de memoria (2 camadas, portao <= 20 GB), quantizacao por streaming, avaliacao bf16 e quantizado (48 janelas), Q e H7.
# O opcional so comeca se terminar (estimativa 14 h + 1 h de avaliacao) antes de terca 24/11 06:00.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOG=experimentos/logs/etapa9b.log
M=Qwen/Qwen2.5-72B
O=experimentos/resultados/etapa9
mkdir -p $O experimentos/modelos/etapa9
piso() { [ "$1" = base ] && echo 1.5 || echo 2.5; }   # v4.3.3: a base tem quedas breves de memoria na troca de camada
flags() { case $1 in base) echo "";; seq) echo "--sequencial";; act) echo "--act-order";; seqact) echo "--sequencial --act-order";; esac; }
until grep -q "^OK" experimentos/logs/download-qwen25-72b.log; do
  pgrep -f "snapshot_download\('Qwen/Qwen2.5-72B'" >/dev/null || { echo "!! download do 72B parou sem OK" >> $LOG; exit 1; }
  sleep 60
done
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-72B/snapshots/*)
roda() {   # $1 metodo
  C=$1; D=experimentos/modelos/etapa9/Qwen2.5-72B-$C-3b-g64-s0; E=experimentos/modelos/etapa9/ensaio-$C
  if [ ! -f experimentos/resultados/etapa9/ensaio-72b-$C.ok ]; then
    echo "== $(date) ensaio de memoria (2 camadas) $C" >> $LOG
    caffeinate -i -s $PY experimentos/gptq_stream.py --model $M --mlx-path $E --bits 3 --seed 0 --hessiana fp32 $(flags $C) --max-camadas 2 >> $LOG 2>&1 || { echo "!! ensaio falhou $C" >> $LOG; return 1; }
    rm -rf $E
    P=$(grep "^\[ensaio\]" $LOG | tail -1 | sed -E 's/.*pico MLX ([0-9.]+) GB.*/\1/')
    if (( P > 20.0 )); then echo "!! portao de memoria reprovado: pico $P GB > 20 GB ($C)" >> $LOG; return 1; fi
  fi
  echo "== $(date) quantizacao $C" >> $LOG
  for T in 1 2 3 4; do                                   # retomada automatica (v4.3): se a trava abortar, continua do disco
    [ -f $D/config.json ] && break
    caffeinate -i -s $PY experimentos/gptq_stream.py --model $M --mlx-path $D --bits 3 --seed 0 --hessiana fp32 $(flags $C) --retomar --piso-gb $(piso $C) >> $LOG 2>&1 && break
    echo "!! tentativa $T da quantizacao $C falhou; retomando" >> $LOG
  done
  [ -f $D/config.json ] || { echo "!! quantizacao falhou $C" >> $LOG; return 1; }
  if [ ! -f $O/Qwen2.5-72B-fp-48.npy ]; then
    echo "== $(date) avaliacao bf16" >> $LOG
    caffeinate -i -s $PY experimentos/avaliar_stream.py $SNAP --saida $O/Qwen2.5-72B-fp-48.npy --janelas 48 >> $LOG 2>&1
  fi
  [ -f $O/Qwen2.5-72B-$C-3b-48.npy ] || { echo "== $(date) avaliacao $C" >> $LOG
  caffeinate -i -s $PY experimentos/avaliar_stream.py $D --saida $O/Qwen2.5-72B-$C-3b-48.npy --janelas 48 >> $LOG 2>&1; }
  $PY experimentos/q_72b.py $1 $2 >> $LOG 2>&1
  echo "== $(date) MARCO 72B $C" >> $LOG
}
roda $1
if [ -n "$2" ]; then
  LIMITE=$(date -j -f "%Y-%m-%d %H:%M" "2026-11-24 06:00" +%s)
  if (( $(date +%s) + 15*3600 < LIMITE )); then roda $2; else echo "== $(date) sem tempo para o opcional ($2)" >> $LOG; fi
  $PY experimentos/q_72b.py $1 $2 >> $LOG 2>&1
fi
echo "== $(date) FIM 72B" >> $LOG
