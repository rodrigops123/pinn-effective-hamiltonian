"""Experiments: a named ExperimentConfig trained once per seed, stored as YAML.

An experiment file is an ExperimentConfig plus an ``experiment`` section::

    experiment:
      name: atom_fock
      description: ...
      seeds: [42, 43, 44]
    physics: {...}
    data: {...}
    model: {...}
    training: {...}     # training.seed is set per run from experiment.seeds

``run_experiment`` writes::

    <output_root>/<name>/<timestamp>_<commit>/
        experiment.yaml   the experiment as run (overrides applied)
        meta.json         git commit and dirty flag, library versions, command, times
        train.log         training log of every seed
        summary.json      final metrics of every seed, mean and std of the couplings
        seed_<s>/         one run directory per seed (see pinn_jc.io.runs)

Seeds that ``train_batch`` supports (configs differing only in the seed, learned
couplings, no validation window, no dropout) train together as one batched model,
which is faster than one run after another and gives the same runs up to rounding.
With ``workers`` > 1 the seeds are split into that many groups (batches, or single
seeds otherwise) trained in parallel processes, one torch thread each; ``train.log``
still lists the groups in order.

With ``checkpoint_root`` batched groups save checkpoints under
``<checkpoint_root>/<name>_<commit7>_<key>/`` (``key`` hashes the experiment, the
output root, ``workers``, ``batched`` and the commit), together with ``run.json``,
which names the run directory in progress. Running the same experiment again
resumes it: into that run directory, from the checkpoints, skipping groups already
saved. The checkpoints are deleted once ``summary.json`` is written.
"""

import hashlib
import io
import json
import logging
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from pinn_jc.io.runs import environment_info, git_info, save_run, write_yaml
from pinn_jc.training import checkpoint as ckpt
from pinn_jc.training.batched import batch_unsupported_reason, train_batch
from pinn_jc.training.config import ExperimentConfig
from pinn_jc.training.trainer import train

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Experiment:
    """A named ``ExperimentConfig`` with its description and seeds."""

    name: str
    description: str
    seeds: tuple[int, ...]
    config: ExperimentConfig

    def __post_init__(self):
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError(
                f"seeds must be a non-empty list of distinct ints: {self.seeds}"
            )
        if not self.name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(
                f"name must be a filesystem-safe identifier, got {self.name!r}"
            )

    def to_dict(self) -> dict:
        """Return the experiment in the YAML layout (``experiment`` section first)."""
        return {
            "experiment": {
                "name": self.name,
                "description": self.description,
                "seeds": list(self.seeds),
            },
            **self.config.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Experiment":
        """Build and validate an experiment from the YAML layout."""
        data = dict(data)
        meta = data.pop("experiment")
        return cls(
            name=meta["name"],
            description=meta.get("description", ""),
            seeds=meta["seeds"],
            config=ExperimentConfig.from_dict(data),
        )

    def with_overrides(self, epochs: int | None = None, seeds=None) -> "Experiment":
        """Return a copy with a different number of epochs and/or seeds."""
        experiment = self
        if epochs is not None:
            training = replace(self.config.training, epochs=epochs)
            experiment = replace(
                experiment, config=replace(self.config, training=training)
            )
        if seeds is not None:
            experiment = replace(experiment, seeds=tuple(seeds))
        return experiment


def load_experiment(path: Path | str) -> Experiment:
    """Read an experiment YAML file."""
    return Experiment.from_dict(yaml.safe_load(Path(path).read_text()))


class DirtyWorkingTreeError(RuntimeError):
    """Raised when a run would not map to a commit (uncommitted tracked changes)."""


def run_experiment(
    experiment: Experiment,
    output_root: Path | str = "saved_artifacts/runs",
    allow_dirty: bool = False,
    progress_bar: bool = True,
    workers: int = 1,
    batched: bool = True,
    checkpoint_root: Path | str | None = None,
    checkpoint_every: float = 900.0,
) -> Path:
    """Train every seed of ``experiment`` and save the results; returns the output dir.

    Refuses to run with uncommitted changes to tracked files unless ``allow_dirty``,
    so that every stored result maps to a commit. With ``batched`` (the default) the
    seeds train as one batched model when ``train_batch`` supports them, otherwise
    one after another with ``train``. With ``workers`` > 1 the seeds are split into
    that many groups trained at once, each in its own process with one torch thread
    and no progress bar.

    With ``checkpoint_root`` batched groups save a checkpoint every
    ``checkpoint_every`` seconds and the run resumes when called again (see the
    module docstring); ``TrainingStopped`` propagates after a stop request.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    git = git_info(Path(__file__).parent)
    if git["dirty"] and not allow_dirty:
        raise DirtyWorkingTreeError(
            "uncommitted changes to tracked files: commit them, or pass allow_dirty=True "
            "(--allow-dirty) for runs that do not need to be reproducible"
        )

    started = datetime.now(UTC)
    commit = (git["commit"] or "nogit")[:7]
    checkpoint_dir, progress = None, None
    if checkpoint_root is not None:
        checkpoint_dir = _checkpoint_dir(
            checkpoint_root, experiment, output_root, workers, batched, git
        )
        progress = _read_progress(checkpoint_dir)
    if progress is not None:
        out_dir = Path(progress["run_dir"])
        progress["sessions_utc"].append(started.isoformat())
    else:
        out_dir = (
            Path(output_root) / experiment.name / f"{started:%Y%m%dT%H%M%SZ}_{commit}"
        )
        out_dir.mkdir(parents=True, exist_ok=False)
        write_yaml(out_dir / "experiment.yaml", experiment.to_dict())
        progress = {"run_dir": str(out_dir), "sessions_utc": [started.isoformat()]}
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "run.json").write_text(json.dumps(progress, indent=2) + "\n")

    # The run log is always written at INFO, whatever the caller's logging setup.
    handler = logging.FileHandler(out_dir / "train.log")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    package_logger = logging.getLogger("pinn_jc")
    previous_level = package_logger.level
    if package_logger.getEffectiveLevel() > logging.INFO:
        package_logger.setLevel(logging.INFO)
    package_logger.addHandler(handler)
    configs = {
        seed: replace(
            experiment.config,
            training=replace(
                experiment.config.training,
                seed=seed,
                progress_bar=progress_bar and workers == 1,
            ),
        )
        for seed in experiment.seeds
    }
    batch = batched and batch_unsupported_reason(list(configs.values())) is None
    groups = _groups(list(configs.values()), workers, batch)
    checkpoints = [None] * len(groups)
    if checkpoint_dir is not None and batch:
        tag = (git["commit"] or "nogit") + ("-dirty" if git["dirty"] else "")
        checkpoints = [
            ckpt.Checkpoint(checkpoint_dir / f"group_{i}.pt", tag, checkpoint_every)
            for i in range(len(groups))
        ]
    elif checkpoint_dir is not None:
        logger.warning("%s: not batched, so no checkpoints", experiment.name)
    if len(progress["sessions_utc"]) > 1:
        logger.info("%s: resuming in %s", experiment.name, out_dir)
    summaries = {}
    try:
        if len(groups) == 1:
            summaries = _train_group(
                experiment.name, groups[0], out_dir, batch, checkpoints[0]
            )
        else:
            summaries = _train_groups_in_parallel(
                experiment.name, groups, out_dir, batch, handler, workers, checkpoints
            )
    finally:
        package_logger.removeHandler(handler)
        package_logger.setLevel(previous_level)
        handler.close()

    meta = {
        "experiment": experiment.name,
        "git": git,
        "environment": environment_info(),
        "command": sys.argv,
        "workers": workers,
        "batched": batch,
        "torch_threads": 1 if len(groups) > 1 else torch.get_num_threads(),
        "started_utc": progress["sessions_utc"][0],
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    if len(progress["sessions_utc"]) > 1:
        meta["resumed_utc"] = progress["sessions_utc"][1:]
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summarize(summaries), indent=2) + "\n"
    )
    if checkpoint_dir is not None:
        shutil.rmtree(checkpoint_dir)
    return out_dir


def _checkpoint_dir(root, experiment, output_root, workers, batched, git) -> Path:
    """Return the checkpoint directory of this experiment, output, grouping and code."""
    key = json.dumps(
        [
            experiment.to_dict(),
            str(Path(output_root).resolve()),
            workers,
            batched,
            git["commit"],
            git["dirty"],
        ],
        sort_keys=True,
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:10]
    commit = (git["commit"] or "nogit")[:7]
    return Path(root) / f"{experiment.name}_{commit}_{digest}"


def _read_progress(checkpoint_dir: Path) -> dict | None:
    """Return the ``run.json`` of an unfinished run to resume, or None."""
    path = checkpoint_dir / "run.json"
    if not path.exists():
        return None
    progress = json.loads(path.read_text())
    run_dir = Path(progress["run_dir"])
    if not run_dir.is_dir() or (run_dir / "summary.json").exists():
        # Gone, or finished before the checkpoints were deleted: start over.
        shutil.rmtree(checkpoint_dir)
        return None
    return progress


def _groups(configs: list, workers: int, batch: bool) -> list[list]:
    """Split the seeds' configs into the groups trained by each worker process."""
    if not batch:
        if workers == 1:
            return [configs]
        return [[config] for config in configs]
    n_groups = min(workers, len(configs))
    size, extra = divmod(len(configs), n_groups)
    groups, start = [], 0
    for i in range(n_groups):
        stop = start + size + (i < extra)
        groups.append(configs[start:stop])
        start = stop
    return groups


def _train_group(
    name: str, configs: list, out_dir: Path, batch: bool, checkpoint=None
) -> dict:
    """Train a group of seeds, save their run directories, return their metrics.

    A batched group whose run directories are all saved (by an earlier session of a
    resumed run) is not trained again; partly saved ones are trained (resumed from
    the checkpoint) and saved again.
    """
    seeds = [config.training.seed for config in configs]
    if not batch:
        summaries = {}
        for config in configs:
            logger.info("%s: seed %d", name, config.training.seed)
            start = time.perf_counter()
            result = train(config)
            summaries[config.training.seed] = _save(
                result, out_dir, time.perf_counter() - start
            )
        return summaries
    saved = [out_dir / f"seed_{seed}" / "metrics.json" for seed in seeds]
    if all(path.exists() for path in saved):
        logger.info("%s: seeds %s already saved", name, seeds)
        return {s: json.loads(p.read_text()) for s, p in zip(seeds, saved, strict=True)}
    for seed in seeds:
        shutil.rmtree(out_dir / f"seed_{seed}", ignore_errors=True)
    logger.info("%s: seeds %s, batched", name, seeds)
    results = train_batch(configs, checkpoint)
    elapsed = results[0].elapsed_seconds
    return {
        result.config.training.seed: _save(result, out_dir, elapsed, len(results))
        for result in results
    }


def _save(result, out_dir: Path, elapsed: float, batch_size: int = 1) -> dict:
    seed = result.config.training.seed
    extra = {"batch_size": batch_size} if batch_size > 1 else None
    save_run(result, out_dir / f"seed_{seed}", elapsed, extra)
    return json.loads((out_dir / f"seed_{seed}" / "metrics.json").read_text())


def _init_worker(stop_handlers: bool = False) -> None:
    torch.set_num_threads(1)
    if stop_handlers:
        ckpt.install_stop_handlers()


def _train_group_in_worker(
    name: str, configs: list, out_dir: Path, batch: bool, checkpoint=None
):
    """``_train_group`` in a worker process; also returns the group's log text."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    package_logger = logging.getLogger("pinn_jc")
    package_logger.setLevel(logging.INFO)
    package_logger.addHandler(handler)
    try:
        metrics = _train_group(name, configs, out_dir, batch, checkpoint)
    finally:
        package_logger.removeHandler(handler)
    return metrics, stream.getvalue()


def _train_groups_in_parallel(
    name, groups, out_dir, batch, log_handler, workers, checkpoints
) -> dict:
    """Train the groups in up to ``workers`` processes; logs come in group order.

    With checkpoints the workers turn SIGTERM into a stop request too.
    """
    summaries = {}
    pool = ProcessPoolExecutor(
        max_workers=min(workers, len(groups)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(checkpoints[0] is not None,),
    )
    try:
        futures = [
            pool.submit(_train_group_in_worker, name, group, out_dir, batch, point)
            for group, point in zip(groups, checkpoints, strict=True)
        ]
        for future in futures:
            metrics, log_text = future.result()
            summaries.update(metrics)
            log_handler.stream.write(log_text)
            log_handler.flush()
    except BaseException:
        pool.shutdown(cancel_futures=True)
        raise
    pool.shutdown()
    return dict(sorted(summaries.items()))


def summarize(metrics_by_seed: dict[int, dict]) -> dict:
    """Collect per-seed final metrics, with the mean and std of the couplings."""
    summary = {"seeds": {str(seed): m for seed, m in metrics_by_seed.items()}}
    couplings = [m["couplings"] for m in metrics_by_seed.values() if "couplings" in m]
    if couplings:
        couplings = np.array(couplings)
        summary["couplings_mean"] = couplings.mean(axis=0).tolist()
        summary["couplings_std"] = couplings.std(axis=0, ddof=0).tolist()
    return summary
