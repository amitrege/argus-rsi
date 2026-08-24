#!/bin/bash
# Launch both arms concurrently (resumable; safe to re-run after interruption).
cd "$(dirname "$0")/.."
mkdir -p runs/logs
nohup .venv/bin/python argus/outer.py --arm pixel --seed 1 \
  > runs/logs/pixel-s1.log 2>&1 &
echo "pixel-s1 pid $!"
nohup .venv/bin/python argus/outer.py --arm judge --seed 1 \
  > runs/logs/judge-s1.log 2>&1 &
echo "judge-s1 pid $!"
