from __future__ import annotations

import json
from pathlib import Path

import pytest

import kvbench.launchers.core as core
from kvbench.launchers.core import (
    LauncherError,
    launch,
    run_folder_relative,
)
from kvbench.launchers.slurm import (
    SlurmEmitError,
    build_parser,
    build_script,
    main as slurm_main,
)
from kvbench.runner.environment import (
    OperationalEnvironmentError,
    resolve_operational,
)
from kvbench.runner.harness_backend import PRODUCTION_RUN_LABEL, HarnessRunBackend
from kvbench.runner.identity import config_hash
from kvbench.tests.factories import resolved_run_config


# --------------------------------------------------------------------------- #
# Operational environment resolution
# --------------------------------------------------------------------------- #


def test_operational_environment_resolves_from_valid_variables(tmp_path: Path) -> None:
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    resolved = resolve_operational(
        {
            "KVBENCH_DATA_ROOT": str(tmp_path),
            "KVBENCH_DEVICE": "cpu",
            "KVBENCH_HF_HOME": str(hf_home),
        }
    )
    assert resolved.data_root == tmp_path
    assert resolved.device == "cpu"
    assert resolved.hf_home == hf_home


def test_operational_environment_hf_home_is_optional(tmp_path: Path) -> None:
    resolved = resolve_operational(
        {"KVBENCH_DATA_ROOT": str(tmp_path), "KVBENCH_DEVICE": "cuda"}
    )
    assert resolved.hf_home is None
    assert resolved.device == "cuda"


def test_operational_environment_refuses_missing_or_invalid_values(
    tmp_path: Path,
) -> None:
    with pytest.raises(OperationalEnvironmentError, match="existing directory"):
        resolve_operational(
            {"KVBENCH_DATA_ROOT": str(tmp_path / "absent"), "KVBENCH_DEVICE": "cpu"}
        )
    with pytest.raises(OperationalEnvironmentError, match="one of"):
        resolve_operational(
            {"KVBENCH_DATA_ROOT": str(tmp_path), "KVBENCH_DEVICE": "mps"}
        )
    with pytest.raises(OperationalEnvironmentError, match="KVBENCH_HF_HOME"):
        resolve_operational(
            {
                "KVBENCH_DATA_ROOT": str(tmp_path),
                "KVBENCH_DEVICE": "cpu",
                "KVBENCH_HF_HOME": str(tmp_path / "absent"),
            }
        )


# --------------------------------------------------------------------------- #
# Core launcher (validation and dispatch; no execution without a clean tree)
# --------------------------------------------------------------------------- #


def test_run_folder_follows_the_canonical_naming() -> None:
    config = resolved_run_config()
    relative = run_folder_relative(config)
    assert relative == Path(
        "longbench",
        "test-only--model",
        "test-only-method",
        "s17",
        config_hash(config),
    )


def test_launcher_refuses_missing_or_malformed_run_config(tmp_path: Path) -> None:
    with pytest.raises(LauncherError, match="does not exist"):
        launch(tmp_path / "absent.json", tmp_path / "staging")
    malformed = tmp_path / "malformed.json"
    malformed.write_text("[]", encoding="utf-8")
    with pytest.raises(LauncherError, match="JSON object"):
        launch(malformed, tmp_path / "staging")


def test_launcher_refuses_needle_with_an_unregistered_rule_pair(tmp_path: Path) -> None:
    # Contract: the launcher import binds ONLY the registered needle-rules-v1
    # pair (needle_registration); any foreign rule pair still resolves to no binding and
    # a production needle run refuses, naming the missing registration -- before any
    # tokenizer or model load.
    config = resolved_run_config()
    config["experiment"]["benchmark"] = {
        "name": "needle",
        "dataset_manifest_key": "needle_corpus",
        "context_length_tokens": 4096,
        "depths": [0.5],
        "samples_per_cell": 1,
        "corpus_split": "train",
    }
    config["experiment"].setdefault("comparison", {})
    config["experiment"]["comparison"]["prompt_rule_id"] = "garbage_prompt_rule"
    config["experiment"]["comparison"]["scoring_rule_id"] = "garbage_scoring_rule"
    path = tmp_path / "needle.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(LauncherError, match="not yet registered"):
        launch(path, tmp_path / "staging")


def test_needle_backend_accepts_production_label_and_refuses_others() -> None:
    # The needle engine backend admits the launcher production label and every test-only
    # label, and refuses any other, exactly as HarnessRunBackend does.
    from kvbench.engine.backend import NeedleBackend, NeedleBackendError
    from kvbench.engine.metering import PerfCounterClock, TorchPeakMemoryMeter

    class _Score:
        identifier = "em_substring"

        def score(self, generated_token_ids, case):  # pragma: no cover - construction only
            return False

    class _Decoder:
        identifier = "needle-decoder"

        def decode(self, token_ids):  # pragma: no cover - construction only
            return ""

    class _Timing:
        identifier = "needle-timing"

        def derive(self, events):  # pragma: no cover - construction only
            raise AssertionError

    def _backend(run_label: str) -> NeedleBackend:
        return NeedleBackend(
            workload_factory=lambda config: (),
            model_factory=lambda config: None,
            eviction_rule_factory=None,
            score_rule=_Score(),
            decoder=_Decoder(),
            timing_rule=_Timing(),
            clock_factory=PerfCounterClock,
            peak_memory_meter_factory=TorchPeakMemoryMeter,
            required_device_type="cpu",
            run_label=run_label,
        )

    assert _backend(PRODUCTION_RUN_LABEL).run_label == PRODUCTION_RUN_LABEL
    assert _backend("test-only-x").run_label == "test-only-x"
    with pytest.raises(NeedleBackendError, match="production label"):
        _backend("production-launch")


def test_launcher_treats_a_finished_folder_as_a_no_op(tmp_path: Path, monkeypatch) -> None:
    config = resolved_run_config()
    path = tmp_path / "run.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    staging = tmp_path / "staging"
    result_dir = staging / run_folder_relative(config)
    result_dir.mkdir(parents=True)
    (result_dir / "config.json").write_text("{}", encoding="utf-8")
    # A completed folder is a no-op even under a slurm identity: the already-complete path
    # short-circuits before any claim logic, so preemption semantics never touch a done cell.
    monkeypatch.setenv("SLURM_JOB_ID", "555")
    evidence = launch(path, staging)
    assert evidence["status"] == "already-complete"
    assert evidence["config_hash"] == config_hash(config)


def test_launcher_refuses_partial_run_debris(tmp_path: Path, monkeypatch) -> None:
    # Foreign/absent leg of the three-way contract: partial debris that this run cannot claim
    # still refuses (concurrent-duplicate protection unchanged).
    config = resolved_run_config()
    path = tmp_path / "run.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    staging = tmp_path / "staging"
    result_dir = staging / run_folder_relative(config)
    result_dir.mkdir(parents=True)
    (result_dir / "predictions.csv").write_text("partial", encoding="utf-8")

    # No slurm identity -> no claim semantics -> refuse (prior behavior).
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(LauncherError, match="partial debris"):
        launch(path, staging)

    # A foreign claim (a different job's id) -> still refuse; a job never wipes another's folder.
    core._launch_claim_path(staging.resolve(), config).write_text(
        json.dumps({"slurm_job_id": "111", "stamped_at": "t"}), encoding="utf-8"
    )
    monkeypatch.setenv("SLURM_JOB_ID", "999")
    with pytest.raises(LauncherError, match="partial debris"):
        launch(path, staging)


def test_same_job_requeue_wipes_its_own_debris_and_reexecutes(
    tmp_path: Path, monkeypatch
) -> None:
    # Same-job leg: a preempted slurm job requeued under the SAME id wipes its own
    # partial folder and re-runs from scratch, instead of the permanent partial-debris refusal.
    # End to end through launch() with the real backend contract on the dev fixture.
    from kvbench.gates.needle_engine import (
        DevGateSettings,
        build_dev_backend,
        build_dev_fixture_repository,
        materialize_dev_config,
    )

    settings = DevGateSettings(depths=(0.5,), samples_per_cell=1, max_new_tokens=3)
    fixture = build_dev_fixture_repository(tmp_path, settings, name="requeue-wipe")
    config = materialize_dev_config(fixture, settings)
    run_config_path = tmp_path / "run.json"
    run_config_path.write_text(json.dumps(config), encoding="utf-8")
    staging = tmp_path / "staging"
    monkeypatch.setattr(core, "_REPO_ROOT", fixture.root)
    monkeypatch.setattr(core, "_build_backend", lambda cfg: build_dev_backend(settings))
    monkeypatch.setenv("SLURM_JOB_ID", "778899")

    first = launch(run_config_path, staging)
    assert first["status"] == "executed"
    result_dir = Path(first["result_dir"])
    assert (result_dir / "config.json").is_file()

    # Simulate a preemption AFTER the artifacts landed but BEFORE publication verified: the
    # canonical folder now holds partial debris (artifacts present, config.json gone).
    (result_dir / "config.json").unlink()
    assert any(result_dir.iterdir())

    second = launch(run_config_path, staging)
    assert second["status"] == "executed"
    assert second["requeue_wipe"]["slurm_job_id"] == "778899"
    assert second["requeue_wipe"]["wiped_result_dir"] == str(result_dir)
    assert (result_dir / "config.json").is_file()  # republished from scratch


def test_launch_claim_is_invisible_to_the_backend_contract(tmp_path: Path) -> None:
    # The claim file in the staging root must not appear in artifact validation nor in the
    # purity snapshot's violation list. Place it exactly where launch() stamps it, then run
    # the REAL execute_backend: a violation would raise BackendContractError, and the claim
    # must be untouched and never counted among the result folder's artifacts.
    from kvbench.gates.needle_engine import (
        DevGateSettings,
        build_dev_backend,
        build_dev_fixture_repository,
        materialize_dev_config,
    )
    from kvbench.runner.backend import RunRequest, execute_backend

    settings = DevGateSettings(depths=(0.5,), samples_per_cell=1, max_new_tokens=3)
    fixture = build_dev_fixture_repository(tmp_path, settings, name="claim-purity")
    config = materialize_dev_config(fixture, settings)
    staging = (tmp_path / "staging").resolve()
    result_dir = staging / run_folder_relative(config)
    result_dir.mkdir(parents=True)

    claim = core._launch_claim_path(staging, config)
    claim.write_text(
        json.dumps({"slurm_job_id": "424242", "stamped_at": "t"}), encoding="utf-8"
    )
    before = claim.read_bytes()

    request = RunRequest(config=config, result_dir=result_dir, staging_root=staging)
    result = execute_backend(build_dev_backend(settings), request, repo_root=fixture.root)

    assert (result.result_dir / "config.json").is_file()  # published: no contract violation
    assert claim.read_bytes() == before  # the backend never touched the claim
    assert claim.name not in {p.name for p in result.result_dir.iterdir()}  # not an artifact


def test_production_run_label_is_accepted_and_others_refused() -> None:
    def unused_factory(config):  # pragma: no cover - never invoked
        raise AssertionError("factories are not exercised at construction")

    backend = HarnessRunBackend(
        pipeline_factory=unused_factory,
        dataset_loader=unused_factory,
        press_factory=unused_factory,
        harness_source=None,  # type: ignore[arg-type]
        run_label=PRODUCTION_RUN_LABEL,
    )
    assert backend.press_binder is None
    from kvbench.runner.harness_backend import HarnessBackendError

    with pytest.raises(HarnessBackendError, match="test-only"):
        HarnessRunBackend(
            pipeline_factory=unused_factory,
            dataset_loader=unused_factory,
            press_factory=unused_factory,
            harness_source=None,  # type: ignore[arg-type]
            run_label="production-launch",
        )


# --------------------------------------------------------------------------- #
# Per-benchmark materialized result-artifact set: RULER and LongBench write the
# pipeline's CSV set, the needle engine its jsonl set, and a run configuration must
# name the set its own backend writes or the contract refuses the run
# --------------------------------------------------------------------------- #


def test_ruler_longbench_materialized_artifact_set() -> None:
    from kvbench.launchers import materialize

    # The artifact set is hashed into run identity, so it is pinned exactly.
    expected = ("config.json", "metrics.json", "predictions.csv", "log.txt")
    assert materialize._RESULT_ARTIFACTS_BY_BENCHMARK["ruler"] == expected
    assert materialize._RESULT_ARTIFACTS_BY_BENCHMARK["longbench"] == expected
    assert set(materialize._RESULT_ARTIFACTS_BY_BENCHMARK) == {"ruler", "longbench", "needle"}


def test_needle_materialized_artifact_set_is_the_engine_jsonl_family() -> None:
    from kvbench.launchers import materialize

    # Exactly the engine's set (kvbench/engine/backend.py NeedleBackend.run) plus config.json.
    assert materialize._RESULT_ARTIFACTS_BY_BENCHMARK["needle"] == (
        "config.json",
        "cases.jsonl",
        "predictions.jsonl",
        "cache_metrics.jsonl",
        "metrics.json",
        "timing.jsonl",
        "log.txt",
    )


def test_materialize_main_writes_the_needle_set_end_to_end(
    tmp_path: Path, monkeypatch
) -> None:
    # Drive the CLI end to end on a disposable committed needle experiment; the written run
    # config must carry the needle jsonl set, not the RULER/LongBench CSV set.
    from kvbench.launchers import materialize
    from kvbench.gates.needle_engine import DevGateSettings, build_dev_fixture_repository

    settings = DevGateSettings(depths=(0.5,), samples_per_cell=1, max_new_tokens=3)
    fixture = build_dev_fixture_repository(tmp_path, settings, name="materialize-needle")
    monkeypatch.setattr(materialize, "_REPO_ROOT", fixture.root)
    out = tmp_path / "runcfg.json"
    code = materialize.main(
        [
            "--experiment", fixture.experiment_relative,
            "--backend-identifier", "test-only-materialize",
            "--results-store-uri", "file:///kvbench-materialize-test/never-published",
            "--out", str(out),
        ]
    )
    assert code == 0
    config = json.loads(out.read_text(encoding="utf-8"))
    assert config["expected_artifacts"] == list(
        materialize._RESULT_ARTIFACTS_BY_BENCHMARK["needle"]
    )


def test_materialize_main_refuses_an_unknown_benchmark(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from kvbench.launchers import materialize

    monkeypatch.setattr(materialize, "_REPO_ROOT", tmp_path)
    experiment = tmp_path / "exp.json"
    experiment.write_text(
        json.dumps(
            {
                "budget": {
                    "mode": "absolute",
                    "translation_rule_id": "x",
                    "kept_tokens_per_kv_head": 1,
                },
                "benchmark": {"name": "mystery"},
            }
        ),
        encoding="utf-8",
    )
    code = materialize.main(
        [
            "--experiment", "exp.json",
            "--backend-identifier", "b",
            "--results-store-uri", "file:///kvbench/never",
            "--out", str(tmp_path / "out.json"),
        ]
    )
    assert code == 1
    assert "no result-artifact set" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()


def test_operational_environment_defaults(tmp_path: Path, monkeypatch) -> None:
    import kvbench.runner.environment as environment

    # KVBENCH_DEVICE defaults to cuda when torch sees a GPU, else cpu.
    resolved = resolve_operational({"KVBENCH_DATA_ROOT": str(tmp_path)})
    assert resolved.device == environment.default_device()
    # KVBENCH_DATA_ROOT defaults to <repository root>/data when that directory exists.
    monkeypatch.setattr(environment, "DEFAULT_DATA_ROOT", tmp_path)
    assert resolve_operational({"KVBENCH_DEVICE": "cpu"}).data_root == tmp_path
    monkeypatch.setattr(environment, "DEFAULT_DATA_ROOT", tmp_path / "absent")
    with pytest.raises(OperationalEnvironmentError, match="KVBENCH_DATA_ROOT is not set"):
        resolve_operational({"KVBENCH_DEVICE": "cpu"})


# --------------------------------------------------------------------------- #
# sbatch emitter
# --------------------------------------------------------------------------- #


def _emitter_arguments(*overrides: str):
    return build_parser().parse_args(
        [
            "--run-config", "kvbench/configs/ruler/example.json",
            "--result-dir", "/data/kvbench-out",
            "--partition", "gpu",
            "--gpus", "1",
            "--time", "04:00:00",
            "--account", "research",
            "--venv", "/data/venv",
            "--data-root", "/data/kvbench-data",
            "--device", "cuda",
            *overrides,
        ]
    )


def test_emitted_script_contains_every_required_line() -> None:
    script = build_script(_emitter_arguments())
    assert script.startswith("#!/bin/bash\n")
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --time=04:00:00" in script
    assert "#SBATCH --account=research" in script
    assert "source /data/venv/bin/activate" in script
    assert "export KVBENCH_DATA_ROOT=/data/kvbench-data" in script
    assert "export KVBENCH_DEVICE=cuda" in script
    assert "export KVBENCH_HF_HOME" not in script
    assert "python -B -m kvbench.launchers.core" in script
    assert "--run-config kvbench/configs/ruler/example.json" in script
    assert "--result-dir /data/kvbench-out" in script


def test_emitted_script_exports_optional_variables_when_provided() -> None:
    script = build_script(
        _emitter_arguments(
            "--hf-home", "/data/hf-cache", "--kvpress-source", "/data/kvpress-src"
        )
    )
    assert "export KVBENCH_HF_HOME=/data/hf-cache" in script
    assert "export KVBENCH_KVPRESS_SOURCE=/data/kvpress-src" in script


def test_emitter_refuses_missing_arguments(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        slurm_main(["--run-config", "x.json"])
    assert excinfo.value.code == 2
    assert "required" in capsys.readouterr().err


def test_emitter_leaves_out_site_values_that_are_not_given() -> None:
    script = build_script(
        build_parser().parse_args(
            ["--run-config", "kvbench/configs/ruler/example.json",
             "--result-dir", "/data/kvbench-out", "--time", "04:00:00"]
        )
    )
    assert "#SBATCH --partition" not in script and "#SBATCH --account" not in script
    assert "#SBATCH --mem" not in script
    assert "source " not in script and "KVBENCH_DATA_ROOT" not in script
    assert "#SBATCH --gres=gpu:1" in script and "export KVBENCH_DEVICE=cuda" in script


def test_emitter_requests_host_memory_when_given() -> None:
    script = build_script(_emitter_arguments("--mem", "96G"))
    assert "#SBATCH --mem=96G" in script


def test_emitter_refuses_degenerate_values() -> None:
    with pytest.raises(SlurmEmitError, match="mem"):
        build_script(_emitter_arguments("--mem", " "))
    with pytest.raises(SlurmEmitError, match="gpus"):
        build_script(_emitter_arguments("--gpus", "0"))
    with pytest.raises(SlurmEmitError, match="partition"):
        build_script(_emitter_arguments("--partition", " "))


def test_emitter_prints_and_never_submits(capsys) -> None:
    code = slurm_main(
        [
            "--run-config", "kvbench/configs/ruler/example.json",
            "--result-dir", "/data/kvbench-out",
            "--partition", "gpu",
            "--gpus", "2",
            "--time", "01:00:00",
            "--account", "research",
            "--venv", "/data/venv",
            "--data-root", "/data/kvbench-data",
            "--device", "cuda",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "#SBATCH --gres=gpu:2" in captured.out
    assert captured.err == ""
