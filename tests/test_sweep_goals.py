import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sweep_goals", ROOT / "sweep_goals.py")
sweep_goals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep_goals)


def arguments(output, *extra):
    return ["--config", str(ROOT / "configs" / "smoke.yaml"), "--output", str(output), "--calibration-tokens", "16",
            "--selection-tokens", "16", "--refine-rounds", "0", *extra]


def read_goals(output):
    return json.loads((output / "summary.json").read_text())["goals"]


def test_sweep_meets_goals_and_reports_infeasible_ones(tmp_path):
    out = tmp_path / "sweep"
    sweep_goals.main(arguments(out, "--loss-goals", "0.05", "--bit-goals", "8", "3", "6"))
    rows = read_goals(out)
    assert [(r["goal_type"], r["goal"], r["status"]) for r in rows] == [
        ("loss", 0.05, "ok"), ("bits", 3, "infeasible"), ("bits", 6, "ok"), ("bits", 8, "ok")]
    assert rows[0]["validation_loss_increase"] <= 0.05
    assert rows[2]["bits_per_weight"] <= 6 and rows[3]["bits_per_weight"] <= 8
    assert "smallest possible" in rows[1]["error"]
    report = json.loads((out / "bits-6" / "search.json").read_text())
    assert rows[2]["test_loss_increase"] == report["test"]["selected"]["loss"] - report["test"]["fp32"]["loss"]
    with open(out / "summary.csv", newline="") as file:
        assert len(list(csv.DictReader(file))) == 4


def test_better_uniform_uses_the_goal_as_limit():
    def row(stage, bits, loss):
        return {"stage": stage, "bits_per_weight": bits, "validation_loss_increase": loss}

    report = {"selected": row("additive", 9.2, 0.009),
              "uniform": [row("uniform block_int8", 8.5, 0.0093), row("uniform fp8_e4m3", 8.0, 0.017),
                          row("uniform bf16", 16.0, -0.003)]}
    assert sweep_goals.better_uniform("loss", 0.01, report) == "block_int8"
    assert sweep_goals.better_uniform("loss", 0.0091, report) == ""
    assert sweep_goals.better_uniform("bits", 10, report) == ""
    assert sweep_goals.better_uniform("bits", 16, report) == "bf16"


def test_reused_profile_gives_the_same_result_as_a_separate_search(tmp_path):
    sweep_goals.main(arguments(tmp_path / "both", "--loss-goals", "0.05", "--bit-goals", "6", "--refine-rounds", "1"))
    sweep_goals.main(arguments(tmp_path / "alone", "--loss-goals", "--bit-goals", "6", "--refine-rounds", "1"))
    both, alone = (json.loads((tmp_path / name / "bits-6" / "search.json").read_text()) for name in ("both", "alone"))
    for key in ("assignment", "selected", "stages", "uniform"):
        assert both[key] == alone[key]
    assert both["test"]["selected"]["loss"] == alone["test"]["selected"]["loss"]


def test_sweep_resumes_and_rejects_changed_settings(tmp_path, monkeypatch):
    out, calls, real = tmp_path / "sweep", [], sweep_goals.search

    def counted(config, **kwargs):
        calls.append((kwargs["target_bits"], kwargs["profile"] is not None))
        return real(config, **kwargs)

    monkeypatch.setattr(sweep_goals, "search", counted)
    sweep_goals.main(arguments(out, "--loss-goals", "--bit-goals", "6"))
    sweep_goals.main(arguments(out, "--loss-goals", "--bit-goals", "6", "8"))
    assert calls == [(6, False), (8, True)] and len(read_goals(out)) == 2
    with pytest.raises(ValueError, match="different settings"):
        sweep_goals.main(arguments(out, "--loss-goals", "--bit-goals", "6", "--seed", "7"))


def test_sweep_does_not_hide_real_errors_or_reuse_other_directories(tmp_path):
    with pytest.raises(ValueError, match="positive number"):
        sweep_goals.main(arguments(tmp_path / "bad", "--loss-goals", "-1", "--bit-goals"))
    with pytest.raises(ValueError, match="at least one goal"):
        sweep_goals.main(arguments(tmp_path / "none", "--loss-goals", "--bit-goals"))
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        sweep_goals.main(arguments(tmp_path / "other", "--loss-goals", "--bit-goals", "6"))
