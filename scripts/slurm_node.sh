#!/usr/bin/env bash
# One Slurm job on one node: train the configs of a manifest written by
# scripts/run_configs.py --manifest, 8 at a time, one core and one thread each.
# Submitted by scripts/cluster.sh, once per node, from the repository root of the clone:
#
#   sbatch -w <node> scripts/slurm_node.sh <manifest> <part> <parts>
#
# The job takes the lines part, part + parts, part + 2 parts, ... (from 0), in order,
# and starts the next one whenever a core is free. The 8 cores are 4 per socket,
# because the cluster's limit is memory bandwidth: Slurm's default packs them into one
# NUMA node, where each trains about 1.6 times slower. Every process is pinned to its
# core, which this cluster's Slurm does not do.
#
# Log of line i: saved_artifacts/slurm/logs/<manifest stamp>_<i>.out, with a line
# "START ..." when it starts and "EXIT <status>" when it ends. train.py prints its peak
# memory there, since the cluster keeps no job accounting.
#
# SIGTERM (scancel) makes every training save a checkpoint and exit 75, then the job
# ends. SIGUSR1, which Slurm sends 5 minutes before the time limit (7 days, the
# partition's maximum), does the same and puts the job back in the queue. A requeued
# job, also after a node failure, skips the configs with a finished run and resumes the
# others from their checkpoints.
#
#SBATCH --job-name=pinn-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-socket=4
#SBATCH --ntasks-per-core=1
#SBATCH --mem=24G  # without it the job takes the whole node's memory
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=saved_artifacts/slurm/logs/job_%j.out
#SBATCH --open-mode=append

set -uo pipefail

usage="usage: sbatch -w <node> scripts/slurm_node.sh <manifest> <part> <parts>"
manifest=${1:?$usage} part=${2:?$usage} parts=${3:?$usage}
stamp=$(basename "$manifest" .txt)
logs=saved_artifacts/slurm/logs/${stamp#manifest_}
mapfile -t lines < "$manifest" || exit 2

say() { echo "$(date '+%F %T') $*"; }

# First hardware thread of each core of the job.
mapfile -t free < <(.venv/bin/python - <<'EOF'
import os
from pathlib import Path

for cpu in sorted(os.sched_getaffinity(0)):
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    if int(siblings.read_text().replace("-", ",").split(",")[0]) == cpu:
        print(cpu)
EOF
)
free=("${free[@]:0:$SLURM_NTASKS}")
[ ${#free[@]} = "$SLURM_NTASKS" ] || {
  say "error: ${#free[@]} cores for $SLURM_NTASKS tasks"
  exit 2
}

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
commit=$(git rev-parse --short HEAD)
say "JOB $SLURM_JOB_ID on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, commit $commit," \
  "cores ${free[*]}, part $part of $parts of $manifest"

declare -A core_of line_of # by process
stopping=0 requeue=0 failed=0

# Once only: train.py takes a second signal as "stop without a checkpoint".
stop() {
  local pid # the trap runs inside reap(), which has a pid of its own
  [ $stopping = 0 ] || return 0
  stopping=1
  say "$1: stopping ${#line_of[@]} trainings"
  for pid in "${!line_of[@]}"; do kill -TERM "$pid" 2>/dev/null; done
}
trap 'stop SIGTERM' TERM
trap 'requeue=1; stop "time limit"' USR1

# Lines whose config already has a finished run: a requeued job must not repeat them.
finished_lines=$(.venv/bin/python scripts/run_configs.py --finished-lines "$manifest") || exit 2
declare -A finished
for i in $finished_lines; do finished[$i]=1; done

start() { # <line number> <core>
  local args
  eval "args=(${lines[$1]})"
  echo "START line $1 $(date '+%F %T') job $SLURM_JOB_ID on $(hostname) core $2," \
    "restart ${SLURM_RESTART_COUNT:-0}, commit $commit: train.py ${args[*]}" >> "${logs}_$1.out"
  # setsid: only stop() signals the training, not also Slurm, which signals this
  # script's process group.
  setsid taskset -c "$2" .venv/bin/python scripts/train.py "${args[@]}" \
    >> "${logs}_$1.out" 2>&1 < /dev/null &
  core_of[$!]=$2 line_of[$!]=$1
  say "START line $1 on core $2: ${args[0]}"
  [ $stopping = 0 ] || kill -TERM $! # the signal came while starting it
}

# Waits for one training to end and frees its core; returns early on a signal.
reap() {
  local pid="" status
  wait -n -p pid "${!line_of[@]}"
  status=$?
  [ -n "${pid:-}" ] || return 0
  echo "EXIT $status" >> "${logs}_${line_of[$pid]}.out"
  say "END line ${line_of[$pid]}, exit $status"
  case $status in
    0 | 75 | 143) ;; # 143: stopped before its training began, nothing to save
    *) failed=$((failed + 1)) ;;
  esac
  free+=("${core_of[$pid]}")
  unset "core_of[$pid]" "line_of[$pid]"
}

for ((i = part; i < ${#lines[@]}; i += parts)); do
  while [ ${#free[@]} = 0 ] && [ $stopping = 0 ]; do reap; done
  [ $stopping = 0 ] || break
  if [ -n "${finished[$i]:-}" ]; then
    # Also if the signal hit it after it saved its results, for cluster.sh status.
    echo "EXIT 0" >> "${logs}_$i.out"
    continue
  fi
  start "$i" "${free[0]}"
  free=("${free[@]:1}")
done
while [ ${#line_of[@]} -gt 0 ]; do reap; done

if [ $requeue = 1 ]; then
  say "REQUEUE"
  scontrol requeue "$SLURM_JOB_ID"
  sleep 60 # until Slurm ends this job
fi
say "JOB END, $failed failed"
[ $failed = 0 ]
