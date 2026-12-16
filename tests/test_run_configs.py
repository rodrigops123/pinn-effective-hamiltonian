import importlib.util
import shlex
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from pinn_jc.experiments import load_experiment

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "run_configs", ROOT / "scripts" / "run_configs.py"
)
run_configs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_configs)


def _write_config(directory, name, epochs, seeds):
    experiment = load_experiment(ROOT / "configs" / "atom_fock.yaml")
    data = experiment.with_overrides(epochs=epochs, seeds=seeds).to_dict()
    data["experiment"]["name"] = name
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_collect_configs_expands_directories_and_drops_repeats(tmp_path):
    (tmp_path / "sub").mkdir()
    b = _write_config(tmp_path, "b", 10, [1])
    a = _write_config(tmp_path / "sub", "a", 10, [1])

    assert run_configs.collect_configs([tmp_path, b]) == [b, a]


def test_plan_jobs_puts_the_most_expensive_first(tmp_path):
    short = _write_config(tmp_path, "short", 100, [1, 2, 3, 4])
    long = _write_config(tmp_path, "long", 300, [1, 2])
    many = _write_config(tmp_path, "many", 100, list(range(10)))

    jobs = run_configs.plan_jobs([short, long, many], cores=5)

    assert [(job.name, job.cores) for job in jobs] == [
        ("many", 1),
        ("long", 1),
        ("short", 1),
    ]
    per_run_epoch = jobs[0].cost / (100 * 10)
    assert [job.cost / per_run_epoch for job in jobs] == pytest.approx([1000, 600, 400])


def test_plan_jobs_caps_the_cores_and_counts_rounds(tmp_path):
    short = _write_config(tmp_path, "short", 100, [1, 2, 3, 4])

    (one,) = run_configs.plan_jobs([short], cores=8, epochs=7)
    (three,) = run_configs.plan_jobs([short], cores=8, workers=3, epochs=7)
    (capped,) = run_configs.plan_jobs([short], cores=2, workers=3)

    assert (one.cores, three.cores, capped.cores) == (1, 3, 2)
    assert three.cost == pytest.approx(one.cost / 2)  # 2 rounds instead of 4


def test_epoch_cost_grows_with_the_grid_and_the_dimension(tmp_path):
    config = load_experiment(_write_config(tmp_path, "a", 10, [1])).config
    finer = replace(config, data=replace(config.data, n_time_steps=2000))

    assert run_configs.epoch_cost(finer) > 3 * run_configs.epoch_cost(config)


def test_finished_runs_needs_the_commit_and_a_summary(tmp_path):
    for run, summary in [
        ("20260101T000000Z_abcdef1", True),
        ("20260102T000000Z_abcdef1", False),
        ("20260103T000000Z_1234567", True),
    ]:
        (tmp_path / "exp" / run).mkdir(parents=True)
        if summary:
            (tmp_path / "exp" / run / "summary.json").write_text("{}")

    assert run_configs.finished_runs(tmp_path, "exp", "abcdef1" + "0" * 33) == [
        tmp_path / "exp" / "20260101T000000Z_abcdef1"
    ]
    assert run_configs.finished_runs(tmp_path, "missing", "abcdef1") == []


def test_run_jobs_respects_the_core_budget_and_reports_failures(tmp_path):
    Job = run_configs.Job
    jobs = [Job(Path(f"{n}.yaml"), n, 2, 1) for n in ("ok1", "bad", "ok2")]
    marker = tmp_path / "running"
    marker.mkdir()

    def command(job):
        # Each job records itself as running, checks at most two others run, then exits.
        code = (
            "import os, sys, time; from pathlib import Path\n"
            f"d = Path({str(marker)!r}); (d / {job.name!r}).touch()\n"
            "time.sleep(0.3); n = len(list(d.iterdir()))\n"
            f"(d / {job.name!r}).unlink(); print('running', n)\n"
            f"sys.exit(3 if {job.name!r} == 'bad' else 0)"
        )
        return [sys.executable, "-c", code]

    failed = run_configs.run_jobs(
        jobs, cores=4, command=command, log_dir=tmp_path / "logs", poll=0.05
    )

    assert failed == [jobs[1]]
    counts = [
        int((tmp_path / "logs" / f"{job.name}.log").read_text().split()[-1])
        for job in jobs
    ]
    assert max(counts) <= 2


def test_main_refuses_to_run_outside_the_repository_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_configs.py", "configs"])

    with pytest.raises(SystemExit, match="repository root"):
        run_configs.main()


def test_manifest_lines_are_the_train_arguments_in_order(tmp_path):
    jobs = [
        run_configs.Job(Path("configs/a b.yaml"), "a b", 1, 2.0),
        run_configs.Job(Path("configs/c.yaml"), "c", 1, 1.0),
    ]
    manifest = tmp_path / "slurm" / "manifest.txt"

    run_configs.write_manifest(
        manifest, jobs, lambda job: [str(job.path), "--output", "out dir"]
    )

    lines = manifest.read_text().splitlines()
    assert [shlex.split(line) for line in lines] == [
        ["configs/a b.yaml", "--output", "out dir"],
        ["configs/c.yaml", "--output", "out dir"],
    ]
    assert run_configs.estimated_core_hours(jobs) == pytest.approx(3.0 / 3.6e6)


def test_finished_lines_of_a_manifest_need_a_summary_at_the_commit(tmp_path):
    configs = [_write_config(tmp_path, name, 10, [1]) for name in ("a", "b", "c")]
    runs = tmp_path / "runs"
    for name, commit, summary in [
        ("a", "abcdef1", False),
        ("b", "abcdef1", True),
        ("c", "1234567", True),
    ]:
        run = runs / name / f"20260101T000000Z_{commit}"
        run.mkdir(parents=True)
        if summary:
            (run / "summary.json").write_text("{}")
    manifest = tmp_path / "manifest.txt"
    jobs = run_configs.plan_jobs(configs, cores=1)
    run_configs.write_manifest(
        manifest, jobs, lambda job: [str(job.path), "--output", str(runs)]
    )

    assert [job.name for job in jobs] == ["a", "b", "c"]
    assert run_configs.finished_lines(manifest, "abcdef1" + "0" * 33) == [1]
