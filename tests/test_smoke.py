"""Smoke tests: data loads, metrics compute, baselines + one FL round run, KG/LLM explain path works."""

import json
from pathlib import Path

import numpy as np

from fedkg.data.partition import load_partitions
from fedkg.eval.metrics import classification_metrics, nasa_score, rmse
from fedkg.eval.significance import paired_test


def test_data_loads(cfg):
    clients, heldout = load_partitions(cfg)
    assert [c.name for c in clients] == ["FD001", "FD002", "FD003"] and heldout.name == "FD004"
    c = clients[0]
    assert c.X_train.shape[1:] == (30, 24) and len(c.X_train) == len(c.y_train)
    assert len(heldout.X_test) == 4  # one last window per test unit
    assert c.y_train.max() <= cfg["data"]["cmapss"]["rul_cap"]


def test_metrics():
    assert rmse([0, 0], [3, 4]) == np.sqrt(12.5)
    assert nasa_score([10], [10]) == 0.0
    assert nasa_score([10], [20]) > nasa_score([10], [0])  # late predictions cost more
    m = classification_metrics(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.4, 0.2]))
    assert 0 < m["f1"] <= 1 and m["pr_auc"] == 1.0
    assert paired_test([1, 2, 3, 4], [1, 2, 3, 4])["wilcoxon_p"] == 1.0


def test_grounding_metric():
    from fedkg.llm.explain import grounding

    g = grounding("HPC wear is likely; also inspect the fan.", "- component 'HPC' --affects--> ...", ["HPC", "fan", "LPT"])
    assert g == {"entities_named": 2, "supported": 1, "unsupported": 1, "grounding_rate": 0.5}


def _metrics(cfg):
    return json.loads((Path(cfg["output_root"]) / cfg["name"] / "metrics.json").read_text())


def test_local_and_centralized(cfg):
    from fedkg import train_centralized, train_local

    for mod, name in ((train_local, "local"), (train_centralized, "centralized")):
        cfg["name"] = name
        mod.run(cfg)
        assert np.isfinite(_metrics(cfg)["heldout"]["rmse"])


def test_one_fl_round_with_dp_and_explain(cfg):
    from fedkg.fl.run_simulation import run
    from fedkg.llm.explain import run as explain

    cfg["fl"].update(strategy="fedprox", proximal_mu=0.01)
    cfg["privacy"]["enabled"] = True
    run(cfg)
    m = _metrics(cfg)
    assert np.isfinite(m["heldout"]["rmse"]) and m["comm_cost"]["total_mb"] > 0 and m["privacy"]["epsilon"] > 0

    cfg.update(name="explain", explain={"source_experiment": "fedavg", "units": [1, 2], "max_facts": 8, "top_sensors": 3},
               llm={"provider": "dummy", "model": "dummy"})
    out = explain(cfg)["explanations"]
    assert len(out) == 2
    assert "knowledge-graph" in out[0]["with_kg"]["prompt"] and "knowledge-graph" not in out[0]["without_kg"]["prompt"]
