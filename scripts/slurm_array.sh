#!/usr/bin/env bash
# One Slurm array task: train the config on line $SLURM_ARRAY_TASK_ID (from 0) of a
# manifest written by scripts/run_configs.py --manifest. Submitted by
# scripts/cluster.sh, from the repository root of the clone on the cluster:
#
#   sbatch --array=0-<N-1>%16 scripts/slurm_array.sh <manifest>
#
# One core and one thread per task. Slurm's SIGTERM (scancel, requeue, or 120 s
# before the time limit) reaches train.py, which saves a checkpoint and exits 75; the
# same line, run again, resumes from it. train.py prints its peak memory ("peak
# memory"), since the cluster keeps no job accounting. The last line of the log is
# "EXIT <status>".
#
#SBATCH --job-name=pinn-sweep
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem=3G  # without it a task takes the whole node's memory
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --output=saved_artifacts/slurm/logs/%A_%a.out
#SBATCH --open-mode=append

set -uo pipefail

manifest=${1:?usage: sbatch --array=... scripts/slurm_array.sh <manifest>}
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$manifest")
[ -n "$line" ] || {
  echo "no line $SLURM_ARRAY_TASK_ID in $manifest"
  echo "EXIT 2"
  exit 2
}
eval "args=($line)"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "$(date '+%F %T') START task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID" \
  "on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, commit $(git rev-parse --short HEAD)"
echo "train.py ${args[*]}"

.venv/bin/python scripts/train.py "${args[@]}" &
child=$!
# --signal=B: sends the signal to this shell only; pass it on to train.py, then wait
# for it to save its checkpoint (a trapped signal interrupts `wait`).
trap 'kill -TERM "$child" 2>/dev/null' TERM
while true; do
  wait "$child"
  status=$?
  kill -0 "$child" 2>/dev/null || break
done
echo "$(date '+%F %T') END task $SLURM_ARRAY_TASK_ID"
echo "EXIT $status"
exit $status
