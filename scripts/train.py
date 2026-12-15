"""Train an experiment from its YAML config, once per seed.

Usage:
    uv run python scripts/train.py configs/atom_fock.yaml
    uv run python scripts/train.py configs/atom_fock.yaml --seeds 42 43 --epochs 100 --allow-dirty
    uv run python scripts/train.py configs/atom_coherent.yaml --workers 5
    uv run python scripts/train.py configs/atom_fock.yaml --no-batch

The seeds train together as one batched model where pinn_jc.training.batched supports
the config (--no-batch trains them one after another, as before).

Results go to saved_artifacts/runs/<name>/<timestamp>_<commit>/ (see pinn_jc.experiments).

Batched training saves a checkpoint every 15 minutes (--checkpoint-every) under
saved_artifacts/checkpoints/ (--checkpoint-dir; --no-checkpoint turns them off), and
on SIGTERM or Ctrl-C, after which it exits with status 75. The same command then
resumes the run where it stopped, into the same run directory; the result is the
same as without the interruption.
"""

import argparse
import logging
import resource
import sys

from pinn_jc.experiments import DirtyWorkingTreeError, load_experiment, run_experiment
from pinn_jc.training import checkpoint

STOPPED = 75  # EX_TEMPFAIL: stopped on request, resume with the same command


def peak_memory_mb() -> float:
    """Peak resident memory of this process and its finished children, in MB."""
    peak = max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes / KiB


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="experiment YAML file")
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="override the config's seeds"
    )
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--output", default="saved_artifacts/runs", help="output root")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run despite uncommitted changes (the result will not map to a commit)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes, one thread each, that split the seeds between them",
    )
    parser.add_argument(
        "--no-batch", action="store_true", help="train the seeds one at a time"
    )
    parser.add_argument("--no-progress", action="store_true", help="hide progress bars")
    parser.add_argument(
        "--checkpoint-dir",
        default="saved_artifacts/checkpoints",
        help="where checkpoints of unfinished runs go",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=float,
        default=900.0,
        help="seconds between checkpoints (default 900)",
    )
    parser.add_argument(
        "--no-checkpoint", action="store_true", help="save no checkpoints"
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(name)s %(message)s"
    )
    experiment = load_experiment(args.config).with_overrides(args.epochs, args.seeds)
    if not args.no_checkpoint:
        checkpoint.install_stop_handlers()
    try:
        out_dir = run_experiment(
            experiment,
            args.output,
            allow_dirty=args.allow_dirty,
            progress_bar=not args.no_progress,
            workers=args.workers,
            batched=not args.no_batch,
            checkpoint_root=None if args.no_checkpoint else args.checkpoint_dir,
            checkpoint_every=args.checkpoint_every,
        )
    except DirtyWorkingTreeError as error:
        sys.exit(f"error: {error}")
    except checkpoint.TrainingStopped as error:
        print(f"{experiment.name}: {error}; run the same command to resume")
        print(f"peak memory {peak_memory_mb():.0f} MB")
        sys.exit(STOPPED)
    print(f"peak memory {peak_memory_mb():.0f} MB", file=sys.stderr)
    print(out_dir)


if __name__ == "__main__":
    main()
