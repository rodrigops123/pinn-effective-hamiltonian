"""Checkpoints of batched training: a resumed run is the run never interrupted."""

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from pinn_jc.experiments import Experiment, load_experiment
from pinn_jc.training import checkpoint as ckpt
from pinn_jc.training.batched import train_batch

CONFIGS = Path(__file__).parents[1] / "configs"
EPOCHS = 16

# Trains the test configs in a fresh process: `stop_after` > 0 requests a stop after
# that many epochs; the results go to `out` for the test to compare.
WORKER = """
import sys
import torch
from pinn_jc.training import checkpoint as ckpt
from pinn_jc.training.batched import train_batch
sys.path.insert(0, sys.argv[1])
from test_checkpoint import configs

path, stop_after, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]
calls = 0
def stop():
    global calls
    calls += 1
    return 0 < stop_after == calls
ckpt.stop_requested = stop
try:
    results = train_batch(configs(), ckpt.Checkpoint(path, tag="t", every_seconds=1e9))
except ckpt.TrainingStopped:
    sys.exit(3)
torch.save(
    [
        {
            "history": r.history.to_arrays(),
            "state": r.state.state_dict(),
            "couplings": r.couplings.state_dict(),
            "elapsed": r.elapsed_seconds,
        }
        for r in results
    ],
    out,
)
"""


def configs(epochs=EPOCHS):
    """Two seeds of a sweep config: window ending mid-run, cosine schedule, frozen
    couplings for the first epochs."""
    config = load_experiment(
        CONFIGS / "initial_states" / "states_e0_jc_w1_init005_ode5.yaml"
    ).config
    data = replace(config.data, n_time_steps=60, n_data_points=60)
    physics = replace(config.physics, dims={"atom": 2, "field": 4})
    training = replace(
        config.training,
        epochs=epochs,
        window_start=0.2,
        window_epochs=10,
        lr_schedule="cosine",
        final_learning_rate=1e-4,
        freeze_couplings_epochs=3,
        progress_bar=False,
    )
    base = replace(config, data=data, physics=physics, training=training)
    return [replace(base, training=replace(training, seed=seed)) for seed in (110, 111)]


def _run(path, out, stop_after=0):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER,
            str(Path(__file__).parent),
            str(path),
            str(stop_after),
            str(out),
        ],
        env=env,
        capture_output=True,
        text=True,
    )


def _assert_identical(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        for key in x["history"]:
            torch.testing.assert_close(
                torch.as_tensor(x["history"][key]),
                torch.as_tensor(y["history"][key]),
                rtol=0,
                atol=0,
                msg=key,
            )
        for part in ("state", "couplings"):
            for name, tensor in x[part].items():
                torch.testing.assert_close(tensor, y[part][name], rtol=0, atol=0)


@pytest.mark.parametrize("stop_after", [2, 7, 12])
def test_a_resumed_run_is_bit_identical_to_an_uninterrupted_one(tmp_path, stop_after):
    # 2: couplings still frozen; 7: inside the window; 12: after it.
    straight = _run(tmp_path / "a.pt", tmp_path / "a.out")
    assert straight.returncode == 0, straight.stderr
    stopped = _run(tmp_path / "b.pt", tmp_path / "b.out", stop_after)
    assert stopped.returncode == 3, stopped.stderr
    assert torch.load(tmp_path / "b.pt", weights_only=False)["epoch"] == stop_after
    resumed = _run(tmp_path / "b.pt", tmp_path / "b.out")
    assert resumed.returncode == 0, resumed.stderr

    a = torch.load(tmp_path / "a.out", weights_only=False)
    b = torch.load(tmp_path / "b.out", weights_only=False)
    _assert_identical(a, b)
    assert len(a[0]["history"]["total_loss"]) == EPOCHS


def test_a_finished_checkpoint_gives_the_results_again(tmp_path):
    checkpoint = ckpt.Checkpoint(tmp_path / "c.pt", tag="t")
    first = train_batch(configs(), checkpoint)
    again = train_batch(configs(), checkpoint)

    for x, y in zip(first, again, strict=True):
        assert x.history.total_loss == y.history.total_loss
        for name, tensor in x.state.state_dict().items():
            torch.testing.assert_close(tensor, y.state.state_dict()[name])
        assert y.elapsed_seconds >= x.elapsed_seconds


def test_a_checkpoint_refuses_other_configs_or_code(tmp_path):
    train_batch(configs(epochs=2), ckpt.Checkpoint(tmp_path / "c.pt", tag="t"))

    with pytest.raises(ckpt.CheckpointMismatchError):
        train_batch(configs(epochs=3), ckpt.Checkpoint(tmp_path / "c.pt", tag="t"))
    with pytest.raises(ckpt.CheckpointMismatchError, match="tag 't'"):
        train_batch(configs(epochs=2), ckpt.Checkpoint(tmp_path / "c.pt", tag="u"))


def test_saves_keep_the_previous_file_for_a_write_cut_short(tmp_path):
    checkpoint = ckpt.Checkpoint(tmp_path / "c.pt")
    checkpoint.save({"epoch": 1})
    checkpoint.save({"epoch": 2})
    assert checkpoint.load()["epoch"] == 2

    checkpoint.path.write_bytes(b"cut short")
    assert checkpoint.load()["epoch"] == 1
    checkpoint.path.unlink()
    assert checkpoint.load()["epoch"] == 1

    checkpoint.remove()
    assert checkpoint.load() is None
    assert not list(tmp_path.iterdir())


@pytest.fixture
def stop_handlers():
    previous = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    ckpt.install_stop_handlers()
    yield
    ckpt.clear_stop()
    signal.signal(signal.SIGTERM, previous[0])
    signal.signal(signal.SIGINT, previous[1])


def test_a_signal_during_checkpointed_training_requests_a_stop(stop_handlers):
    with ckpt.active():
        os.kill(os.getpid(), signal.SIGTERM)
        assert ckpt.stop_requested()
        with pytest.raises(SystemExit):  # a second signal stops at once
            os.kill(os.getpid(), signal.SIGTERM)


def test_a_signal_without_checkpointed_training_stops_at_once(stop_handlers):
    with pytest.raises(SystemExit) as stopped:
        os.kill(os.getpid(), signal.SIGTERM)
    assert stopped.value.code == 128 + signal.SIGTERM
    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGINT)
    assert not ckpt.stop_requested()


def _train_script(config, output, checkpoints, *extra):
    return [
        sys.executable,
        str(Path(__file__).parents[1] / "scripts" / "train.py"),
        str(config),
        "--output",
        str(output),
        "--checkpoint-dir",
        str(checkpoints),
        "--allow-dirty",
        "--no-progress",
        "--log-level",
        "WARNING",
        *extra,
    ]


def test_train_script_stops_on_sigterm_and_resumes_into_the_same_run(tmp_path):
    experiment = Experiment("ckpt", "", (110, 111), configs(epochs=400)[0])
    config = tmp_path / "ckpt.yaml"
    config.write_text(yaml.safe_dump(experiment.to_dict(), sort_keys=False))
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    checkpoints = tmp_path / "checkpoints"

    process = subprocess.Popen(
        _train_script(config, tmp_path / "b", checkpoints, "--checkpoint-every", "0"),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 60
    while not list(checkpoints.glob("*/group_0.pt")):
        assert process.poll() is None, process.stdout.read()
        assert time.monotonic() < deadline
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    output = process.communicate(timeout=60)[0]
    assert process.returncode == 75, output
    (run_dir,) = (tmp_path / "b" / "ckpt").iterdir()
    assert not (run_dir / "summary.json").exists()
    epoch = torch.load(next(checkpoints.glob("*/group_0.pt")), weights_only=False)[
        "epoch"
    ]
    assert 0 < epoch < 400

    resumed = subprocess.run(
        _train_script(config, tmp_path / "b", checkpoints),
        env=env,
        capture_output=True,
        text=True,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.stdout.strip() == str(run_dir)
    assert not list(checkpoints.iterdir())
    meta = json.loads((run_dir / "meta.json").read_text())
    assert len(meta["resumed_utc"]) == 1

    straight = subprocess.run(
        _train_script(config, tmp_path / "a", checkpoints),
        env=env,
        capture_output=True,
        text=True,
    )
    assert straight.returncode == 0, straight.stderr
    (reference,) = (tmp_path / "a" / "ckpt").iterdir()
    for seed in (110, 111):
        a = np.load(reference / f"seed_{seed}" / "history.npz")
        b = np.load(run_dir / f"seed_{seed}" / "history.npz")
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
