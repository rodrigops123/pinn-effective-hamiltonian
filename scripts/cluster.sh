#!/usr/bin/env bash
# Run experiments on a Slurm cluster, one 8-core job per node, driven from this
# computer by SSH.
#
#   scripts/cluster.sh up [ref]        clone or update the repository on the cluster at
#                                      ref (default HEAD, must be pushed), uv sync, run
#                                      the tests in a Slurm job; refused while our jobs
#                                      run
#   scripts/cluster.sh submit <configs...> [--epochs N] [--seeds S...] [--output DIR]
#                                      train the configs not yet finished at the cluster's
#                                      commit (run_configs.py --manifest), longest
#                                      first: one job of 8 cores on each of 2 nodes
#                                      (slurm_node.sh), 16 configs at a time
#   scripts/cluster.sh status          progress, our jobs, failures, other users, load
#   scripts/cluster.sh log [line]      last line of each running config's log, or follow
#                                      the log of one manifest line
#   scripts/cluster.sh fetch           copy saved_artifacts/ (not checkpoints) into the
#                                      main checkout here: the copy of record
#   scripts/cluster.sh cancel          stop our jobs; running configs save a checkpoint
#   scripts/cluster.sh resume          submit the last submission again: finished
#                                      configs are skipped, checkpointed ones resume;
#                                      refused while any of our jobs is queued. If a
#                                      node stays down: cancel, then resume uses the rest
#   scripts/cluster.sh ssh             shell on the cluster, in the repository
#
# Settings, as environment variables:
#   PINN_CLUSTER_HOST   SSH destination, e.g. a Host of ~/.ssh/config (required)
#   PINN_CLUSTER_DIR    clone on the cluster, from the home directory
#                       (projects/pinn-effective-hamiltonian)
#   PINN_CLUSTER_Q      cluster core time / M3 Pro core time, for the ETA in status
#
# Training saves a checkpoint every 15 minutes and on SIGTERM, so after an outage
# `resume` loses at most that much per running config. Nothing is installed system-wide:
# uv goes to ~/.local/bin and the environment to the clone's .venv.

set -euo pipefail

HOST=${PINN_CLUSTER_HOST:-}
REMOTE_DIR=${PINN_CLUSTER_DIR:-projects/pinn-effective-hamiltonian}
Q=${PINN_CLUSTER_Q:-}
MAX_TASKS=16 # cores agreed with the group; do not raise
PER_NODE=8    # cores per node, 4 per socket (slurm_node.sh)
JOB_NAME=pinn-sweep
SLURM_DIR=saved_artifacts/slurm

die() {
  echo "error: $*" >&2
  exit 1
}

remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 "$HOST" "$@"; }

# Runs a bash script from stdin with the given arguments, each shell-quoted, since
# ssh joins its arguments into one command line for the remote shell.
remote_script() {
  remote "bash -s --$(printf ' %q' "$REMOTE_DIR" "$JOB_NAME" "$SLURM_DIR" "$MAX_TASKS" "$PER_NODE" "$@")"
}

# Full hash of a ref of the current repository, which must be on GitHub.
pushed_commit() {
  local sha
  sha=$(git rev-parse --verify --quiet "$1^{commit}") || die "unknown ref: $1"
  git fetch -q origin
  [ -n "$(git branch -r --contains "$sha")" ] ||
    die "commit ${sha:0:7} is not on GitHub: push its branch first (git push -u origin <branch>)"
  echo "$sha"
}

our_jobs() { remote "squeue -h -u \$USER -n $JOB_NAME -r | wc -l" | tr -d ' '; }

refuse_while_queued() {
  local n
  n=$(our_jobs)
  [ "$n" = 0 ] || die "$n of our jobs are still queued or running (status; cancel)"
}

cmd_up() {
  local sha
  refuse_while_queued
  sha=$(pushed_commit "${1:-HEAD}")
  remote_script "$(git remote get-url origin)" "$sha" <<'EOF'
set -euo pipefail
dir=$1 url=$6 sha=$7
[ -x ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh |
  env UV_NO_MODIFY_PATH=1 sh >/dev/null
export PATH=$HOME/.local/bin:$PATH
mkdir -p "$(dirname "$dir")"
[ -d "$dir" ] || git clone -q "$url" "$dir"
cd "$dir"
[ -z "$(git status --porcelain --untracked-files=no)" ] ||
  { echo "error: the clone has local changes"; exit 1; }
git fetch -q origin
git checkout -q --detach "$sha"
uv sync -q --frozen --all-groups
echo "checked out $(git log -1 --format='%h %s')"
echo "running the tests in a Slurm job..."
if srun -J pinn-tests -c 4 --mem=4G --time=00:30:00 env OMP_NUM_THREADS=4 .venv/bin/pytest -q -p no:cacheprovider | tail -n 15; then
  echo "tests passed"
else
  echo "WARNING: tests failed. Expected on x86 (rounding): test_train_with_learned_couplings goldens and"
  echo "test_a_batch_of_one_is_the_same_run_as_in_a_larger_batch. Look into any other failure."
fi
EOF
}

# submit_manifest <run_configs.py arguments...>: manifest, then one job per node.
submit_manifest() {
  remote_script "$@" <<'EOF'
set -euo pipefail
dir=$1 job=$2 slurm=$3 max=$4 per_node=$5
shift 5
cd "$dir"
mkdir -p "$slurm/logs"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
manifest=$slurm/manifest_$stamp.txt
.venv/bin/python scripts/run_configs.py "$@" --manifest "$manifest"
n=$(wc -l < "$manifest")
printf '%q ' "$@" > "$slurm/last_submit"
if [ "$n" = 0 ]; then
  echo "nothing to train"
  exit 0
fi
# Named nodes: Slurm would pack both jobs on the first one.
mapfile -t nodes < <(sinfo -h -N -t idle,mix -o %N | sort -u | head -n $((max / per_node)))
parts=${#nodes[@]}
[ "$parts" -gt 0 ] || { echo "error: no node is available (sinfo)"; exit 1; }
[ "$parts" -le "$n" ] || parts=$n
tasks=$(((n + parts - 1) / parts))
[ "$tasks" -le "$per_node" ] || tasks=$per_node
echo "$stamp" > "$slurm/last_job"
for ((part = 0; part < parts; part++)); do
  id=$(sbatch --parsable -w "${nodes[part]}" --ntasks="$tasks" --mem="$((3 * tasks))G" \
    scripts/slurm_node.sh "$manifest" "$part" "$parts")
  echo "submitted job $id: $tasks cores on ${nodes[part]}"
done
echo "$n configs, $((parts * tasks)) at a time, commit $(git rev-parse --short HEAD)"
echo "logs: $dir/$slurm/logs/${stamp}_<line>.out"
EOF
}

cmd_submit() {
  [ $# -gt 0 ] || die "usage: scripts/cluster.sh submit <configs or directories...> [--epochs N] [--seeds S...] [--output DIR]"
  refuse_while_queued
  submit_manifest "$@"
}

cmd_resume() {
  local args
  refuse_while_queued
  args=$(remote "cat $REMOTE_DIR/$SLURM_DIR/last_submit 2>/dev/null") ||
    die "nothing submitted yet"
  echo "resubmitting: $args"
  eval "submit_manifest $args"
}

cmd_status() {
  remote_script "$Q" <<'EOF'
set -uo pipefail
dir=$1 job=$2 slurm=$3 max=$4 q=$6
cd "$dir" || { echo "no clone at ~/$dir (scripts/cluster.sh up)"; exit 1; }
echo "commit $(git log -1 --format='%h %s')"
if [ -f "$slurm/last_submit" ]; then
  eval "args=($(cat "$slurm/last_submit"))"
  line=$(.venv/bin/python scripts/run_configs.py "${args[@]}" --manifest /dev/null | tail -n 1)
  echo "progress: ${line#* MANIFEST }"
  hours=$(sed -n 's/.*, \([0-9]*\) core-hours.*/\1/p' <<<"$line")
  if [ -n "$q" ] && [ -n "$hours" ]; then
    awk -v h="$hours" -v q="$q" -v m="$max" \
      'BEGIN { d = h * q / m / 24; printf "ETA at q = %s on %d cores: %.1f days (%.0f core-hours left)\n", q, m, d, h * q }'
  fi
fi
echo
echo "our jobs:"
jobs=$(squeue -h -u "$USER" -n "$job" -o '  %.10i %.10T %.12M %.3C hardware threads  %R')
echo "${jobs:-  none queued}"
if [ -f "$slurm/last_job" ]; then
  stamp=$(cat "$slurm/last_job")
  finished=0 stopped=0 running=0 failed=()
  for log in "$slurm/logs/${stamp}"_*.out; do
    [ -e "$log" ] || continue
    case $(grep -E '^(START|EXIT) ' "$log" | tail -n 1) in
      "EXIT 0") finished=$((finished + 1)) ;;
      "EXIT 75" | "EXIT 143") stopped=$((stopped + 1)) ;;
      START*) running=$((running + 1)) ;;
      *) failed+=("$log") ;;
    esac
  done
  state="running"
  grep -q RUNNING <<<"$jobs" || state="interrupted"
  echo
  echo "submission $stamp: $finished finished, $running $state, $stopped stopped with a checkpoint (resume continues them), ${#failed[@]} failed"
  for log in ${failed[@]+"${failed[@]}"}; do echo "  FAILED: $log"; done
fi
echo
echo "other users:"
others=$(squeue -h -o '%u %T %C' | awk -v me="$USER" '$1 != me { c[$1" "$2] += $3 } END { for (k in c) print "  " k, c[k], "cores" }')
echo "${others:-  none}"
echo "load: $(uptime | sed 's/.*load average/load average/')"
EOF
}

cmd_log() {
  if [ $# -gt 0 ]; then
    remote -t "cd $REMOTE_DIR && tail -n 50 -F $SLURM_DIR/logs/\$(cat $SLURM_DIR/last_job)_$1.out"
    return
  fi
  remote_script <<'EOF'
set -uo pipefail
dir=$1 job=$2 slurm=$3
cd "$dir"
stamp=$(cat "$slurm/last_job") || { echo "nothing submitted yet"; exit 1; }
for log in $(ls -v "$slurm/logs/${stamp}"_*.out); do
  [[ $(grep -E '^(START|EXIT) ' "$log" | tail -n 1) == START* ]] || continue
  line=${log##*_}
  printf '%4s  %s\n' "${line%.out}" "$(tail -n 1 "$log")"
done
EOF
}

cmd_fetch() {
  local main
  main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
  mkdir -p "$main/saved_artifacts"
  rsync -a --exclude checkpoints/ -e "ssh -o BatchMode=yes" \
    "$HOST:$REMOTE_DIR/saved_artifacts/" "$main/saved_artifacts/"
  echo "copied the cluster's saved_artifacts/ (without checkpoints) into $main/saved_artifacts/"
}

cmd_cancel() {
  remote "scancel -u \$USER -n $JOB_NAME"
  echo "cancelled; running configs save a checkpoint (scripts/cluster.sh resume continues)"
}

cmd_ssh() {
  remote -t "cd $REMOTE_DIR && exec bash -l"
}

[ -n "$HOST" ] || die "set PINN_CLUSTER_HOST to the cluster's SSH destination"
[ $# -gt 0 ] || die "usage: scripts/cluster.sh up|submit|status|log|fetch|cancel|resume|ssh (see the header)"
cmd=$1
shift
case $cmd in
  up | submit | status | log | fetch | cancel | resume | ssh) "cmd_$cmd" "$@" ;;
  *) die "unknown command: $cmd" ;;
esac
