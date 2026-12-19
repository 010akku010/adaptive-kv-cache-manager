#!/bin/bash
# usage: run_one.sh WORKLOAD REGIME PROFILE(assumed|t4)
w=$1; r=$2; p=$3
extra=""
[ "$p" = t4 ] && extra="--profile-file results/gpu/profile.json"
out=results/final/${w}_${r}_${p}
start=$(date +%s)
PYTHONIOENCODING=utf-8 python -m src.experiment --workloads $w --regime $r --set full --seeds 10 $extra --out $out.json > $out.txt 2>&1
echo "$w $r $p exit=$? $(( $(date +%s) - start ))s" >> results/final/done.log
