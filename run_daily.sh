#!/bin/bash
# Football AI daily pipeline: settle yesterday's bets, update data, predict upcoming matches.

cd /home/mmconnectafrica/ml/football-ai || exit 1
PY=/home/mmconnectafrica/ml/football-ai/venv/bin/python

mkdir -p logs
LOG="logs/daily_$(date +%Y-%m-%d).log"
exec >> "$LOG" 2>&1

echo "===== START $(date '+%Y-%m-%d %H:%M:%S') ====="

echo "--- 1. Settle finished bets ---"
$PY step13c_settle.py

echo "--- 2. Update data + predict ---"
$PY step8_bigdata.py \
  && $PY step15_pinnacle.py \
  && $PY step14_odds_api.py \
  && $PY step14b_predict_api.py
STATUS=$?

echo "===== END $(date '+%Y-%m-%d %H:%M:%S')  (exit code: $STATUS) ====="
