#!/bin/bash
# Pic de mémoire (RSS, Go) de toute la session d'un processus (lui + ses fils, ex. processus joblib),
# échantillonné toutes les 2 s. Usage : scripts/memwatch.sh PID FICHIER_SORTIE
pid=$1; out=$2; peak=0
sid=$(ps -o sid= -p "$pid" | tr -d ' ')
while kill -0 "$pid" 2>/dev/null; do
  kb=$(ps -o rss= --sid "$sid" 2>/dev/null | awk '{s+=$1} END {print s+0}')
  if [ "$kb" -gt "$peak" ]; then peak=$kb; echo "$(date +%H:%M:%S) pic $(awk -v k=$kb 'BEGIN{printf "%.2f", k/1048576}') Go" > "$out"; fi
  sleep 2
done
