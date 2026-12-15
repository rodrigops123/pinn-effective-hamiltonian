"""Checkpoints of a batched training, so an interrupted run resumes where it stopped.

``train_batch`` given a ``Checkpoint`` saves everything its loop depends on: the
epoch, the stacked networks and couplings, the Adam and scheduler states, the
history so far, the RNG states and the seconds trained so far. It saves every
``every_seconds`` of wall time, at the last epoch, and when a stop was requested
(``request_stop``, e.g. from the SIGTERM handler of ``install_stop_handlers``), after
which it raises ``TrainingStopped``. Called again with the same checkpoint it resumes
from the saved epoch. A resumed run is bit-identical to one never interrupted (on
the same machine and torch threads): the growing window is a function of the epoch
alone, and the data are simulated again, deterministically.

Each save is atomic and keeps the previous file (``<name>.prev``): a power cut during
a write leaves one of the two readable.
"""

import hashlib
import json
import logging
import os
import random
import signal
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

FORMAT = 1
_stop_requested = False
_active = 0  # checkpointed trainings running in this process


class TrainingStopped(Exception):
    """Raised by ``train_batch`` after saving a checkpoint on a stop request."""


class CheckpointMismatchError(ValueError):
    """Raised when a checkpoint belongs to other configs or another code version."""


@dataclass(frozen=True)
class Checkpoint:
    """Where and how often ``train_batch`` saves its state.

    Parameters
    ----------
    path : Path
        Checkpoint file; ``<path>.prev`` holds the previous one.
    tag : str
        Identifies the code, e.g. the git commit; a resume refuses another tag.
    every_seconds : float
        Wall-time interval between saves.
    """

    path: Path
    tag: str = ""
    every_seconds: float = 900.0

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))

    @property
    def previous(self) -> Path:
        """The previous checkpoint, kept until the next save succeeds."""
        return self.path.with_name(self.path.name + ".prev")

    def save(self, payload: dict) -> None:
        """Write ``payload`` atomically, keeping the file it replaces as ``previous``."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        if self.path.exists():
            os.replace(self.path, self.previous)
        os.replace(tmp, self.path)
        _fsync_dir(self.path.parent)

    def load(self) -> dict | None:
        """Return the newest readable checkpoint, or None if there is none."""
        for path in (self.path, self.previous):
            if not path.exists():
                continue
            try:
                return torch.load(path, map_location="cpu", weights_only=False)
            except Exception as error:  # a file cut short by a crash
                logger.warning("unreadable checkpoint %s: %s", path, error)
        return None

    def remove(self) -> None:
        """Delete the checkpoint files."""
        for path in (
            self.path,
            self.previous,
            self.path.with_name(self.path.name + ".tmp"),
        ):
            path.unlink(missing_ok=True)


def fingerprint(configs, tag: str) -> str:
    """Hash of the configs and the code tag, which a resume must match.

    ``training.progress_bar`` is left out: it does not change the training.
    """
    dicts = [
        replace(c, training=replace(c.training, progress_bar=False)).to_dict()
        for c in configs
    ]
    text = json.dumps([dicts, tag], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def rng_states() -> dict:
    """Return the torch, numpy and python RNG states."""
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def set_rng_states(states: dict) -> None:
    """Restore RNG states saved by ``rng_states``."""
    torch.set_rng_state(states["torch"])
    np.random.set_state(states["numpy"])
    random.setstate(states["python"])


def request_stop() -> None:
    """Ask a running ``train_batch`` to save a checkpoint and stop after this epoch."""
    global _stop_requested
    _stop_requested = True


def stop_requested() -> bool:
    """Whether ``request_stop`` was called (and not cleared)."""
    return _stop_requested


def clear_stop() -> None:
    """Forget a stop request."""
    global _stop_requested
    _stop_requested = False


@contextmanager
def active():
    """Mark a checkpointed training as running, for the handlers of ``install_stop_handlers``."""
    global _active
    _active += 1
    try:
        yield
    finally:
        _active -= 1


def install_stop_handlers() -> None:
    """Turn SIGTERM and SIGINT into a stop request while a checkpointed training runs.

    Slurm sends SIGTERM when a job is cancelled or requeued. Outside a checkpointed
    training, or on a second signal, they stop the process at once as usual
    (``SystemExit`` for SIGTERM, ``KeyboardInterrupt`` for SIGINT).
    """

    def handler(signum, frame):
        if _active and not _stop_requested:
            logger.warning("signal %d: saving a checkpoint and stopping", signum)
            request_stop()
        elif signum == signal.SIGINT:
            raise KeyboardInterrupt
        else:
            raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
