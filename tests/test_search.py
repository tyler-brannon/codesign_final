from itertools import product
import json

import numpy as np
import pytest

from gpt2_precision.cli import main
from gpt2_precision.config import TrainConfig, load_config
from gpt2_precision.engine import evaluate_run, train
from gpt2_precision.search import pareto_frontier, search, smallest_passing


def test_frontier_matches_brute_force_at_every_budget():
    rng = np.random.default_rng(0)
    for trial in range(60):
        sizes = rng.integers(1, 5, size=rng.integers(1, 7))
        costs = [rng.integers(1, 12, size=n) for n in sizes]
        # Refinement errors can be negative; coarse values also create ties.
        errors = [np.round(rng.normal(size=n), trial % 3) for n in sizes]
        totals = [(sum(c[j] for c, j in zip(costs, pick)), sum(e[j] for e, j in zip(errors, pick)))
                  for pick in product(*(range(n) for n in sizes))]
        frontier = pareto_frontier(costs, errors)
        for budget in range(int(sum(c.max() for c in costs)) + 2):
            feasible = [error for cost, error in totals if cost <= budget]
            index = frontier.within(budget)
            if not feasible:
                assert index is None
                continue
            assert frontier.errors[index] == pytest.approx(min(feasible), abs=1e-12)
            picks = frontier.choices(index)
            assert sum(c[j] for c, j in zip(costs, picks)) == frontier.costs[index] <= budget
            assert sum(e[j] for e, j in zip(errors, picks)) == pytest.approx(frontier.errors[index], abs=1e-12)


def test_frontier_never_uses_non_finite_errors():
    frontier = pareto_frontier([[1, 2], [1, 5]], [[float("inf"), 0.1], [0.3, float("nan")]])
    assert len(frontier) == 1 and frontier.choices(0) == [1, 0]
    with pytest.raises(ValueError, match="finite"):
        pareto_frontier([[1]], [[float("nan")]])


def test_bisection_returns_smallest_passing_point():
    frontier = pareto_frontier([range(1, 101)], [np.linspace(1, 0, 100)])
    for expected in (0, 1, 50, 99):
        assert smallest_passing(frontier, lambda i: frontier.errors[i], frontier.errors[expected]) == expected
    assert smallest_passing(frontier, lambda i: frontier.errors[i], -1) is None
    assert smallest_passing(frontier, lambda i: float("nan"), 1) is None


def tiny_config(output, **kwargs):
    return TrainConfig(model="tiny", init="random", synthetic=True, context_length=16, eval_stride=8,
                       synthetic_train_tokens=129, synthetic_eval_tokens=65, device="cpu", epochs=1,
                       warmup_steps=0, lr=0.001, min_lr=0.0001, output=str(output), **kwargs).validate()


@pytest.mark.parametrize("goal", [{"target_bits": 7.0}, {"max_loss_increase": 0.02}])
def test_search_outputs_reproduce_the_reported_result(tmp_path, goal):
    report = search(tiny_config(tmp_path / "out"), calibration_tokens=32, selection_tokens=32, **goal)
    if "target_bits" in goal:
        assert report["selected"]["bits_per_weight"] <= 7.0
    else:
        assert report["selected"]["validation_loss_increase"] <= 0.02
    storage = report["storage"]
    assert report["selected"]["bytes"] == storage["weight_payload_bytes"] + storage["scale_bytes"]
    assert len(report["assignment"]) == 10 and "lm_head.weight" not in report["assignment"]
    policy = load_config(tmp_path / "out" / "policy.yaml")
    assert policy.layer_formats == report["assignment"]
    for keep_packed in (False, True):
        packed = evaluate_run(checkpoint_path=tmp_path / "out" / "weights.packed.pt", packed=True,
                              keep_packed=keep_packed)
        assert packed["metrics"]["loss"] == report["test"]["selected"]["loss"]
    with pytest.raises(FileExistsError):
        search(tiny_config(tmp_path / "out"), **goal)


def test_search_respects_embedding_policy_and_rejects_impossible_goals(tmp_path):
    cfg = tiny_config(tmp_path / "out", quantize_embeddings=False)
    settings = {"calibration_tokens": 16, "selection_tokens": 16, "refine_rounds": 0}
    with pytest.raises(ValueError, match="smallest possible"):
        search(cfg, target_bits=3, **settings)
    with pytest.raises(ValueError, match="exactly one"):
        search(cfg, **settings)
    report = search(cfg, target_bits=5, **settings)
    assert all(".h." in name for name in report["assignment"])


def test_cli_search_from_checkpoint_then_bench(tmp_path):
    train(tiny_config(tmp_path / "run"))
    common = ["--model", "tiny", "--init", "random", "--synthetic", "--device", "cpu", "--context-length", "16",
              "--eval-stride", "8"]
    main(["search", *common, "--checkpoint", str(tmp_path / "run" / "best.pt"), "--target-bits", "8",
          "--candidates", "bf16", "block_fp8_e4m3", "block_fp6_e2m3", "block_fp4_e2m1", "--refine-rounds", "0",
          "--calibration-tokens", "16", "--selection-tokens", "16", "--output", str(tmp_path / "search")])
    main(["bench", "--checkpoint", str(tmp_path / "search" / "weights.packed.pt"), "--device", "cpu",
          "--context-length", "16", "--repeats", "2", "--output", str(tmp_path / "bench.json")])
    rows = {r["mode"]: r for r in json.loads((tmp_path / "bench.json").read_text())["results"]}
    assert rows["packed"]["weight_bytes"] < rows["dense_fp32"]["weight_bytes"] / 2
