#!/bin/bash
# wait for each needed tr file, then match
PY=/c/dev/DeadByMapper/.claude/worktrees/agent-a3319efc0c04bd06e/.venv/Scripts/python.exe
export CVT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /c/Users/wills/AppData/Local/Temp/claude/s/936678127403/scratchpad/m17/fixed
while [ $# -gt 0 ]; do a=$1; b=$2; shift 2
  for k in $a $b; do f=tr/${k/\#/-}.json; case $k in 2026-12-16*|2026-11-10_155752*) n=0; while [ ! -f $f ] && [ $n -lt 60 ]; do sleep 5; n=$((n+1)); done;; esac; done
  $PY xl.py "$a" "$b" </dev/null
done
