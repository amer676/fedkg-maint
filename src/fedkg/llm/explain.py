"""Grounded explanations of model predictions, with vs. without retrieved KG facts.

    python -m fedkg.llm.explain --config configs/explain.yaml   (after `make fedavg`)
"""

import json
from pathlib import Path

import numpy as np
import torch

from fedkg.config import cli, get_device, output_dir, write_metrics
from fedkg.data.partition import client_names, load_client, task_of
from fedkg.engine import predict
from fedkg.kg.retrieve import retrieve_facts
from fedkg.llm.base import LLM, get_llm
from fedkg.models import build_model

SYSTEM = ("You assist maintenance engineers. Explain the model's prediction using only the evidence given. "
          "If the evidence does not support a cause, say so. Recommend one next maintenance step. Max 120 words.")


def top_sensors(window: np.ndarray, feature_names: list[str], k: int = 3) -> list[tuple[str, float]]:
    """Features whose recent (last 5 steps) z-scores deviate most from the client's normal."""
    z = window[-5:].mean(axis=0)
    idx = np.argsort(-np.abs(z))[:k]
    return [(feature_names[i], float(z[i])) for i in idx]


def build_prompt(machine: str, prediction: float, task: str, sensors: list[tuple[str, float]],
                 facts: list[str] | None) -> str:
    pred = f"predicted remaining useful life: {prediction:.0f} cycles" if task == "regression" \
        else f"predicted failure probability within the horizon: {prediction:.2f}"
    lines = [f"Machine: {machine}", f"Model output: {pred}", "Most deviating signals (z-score vs. this site's normal):"]
    lines += [f"- {name}: {z:+.2f}" for name, z in sensors]
    if facts is not None:
        lines += ["Maintenance knowledge-graph facts:"] + [f"- {f}" for f in facts]
    return "\n".join(lines)


def explain(llm: LLM, machine: str, prediction: float, task: str, sensors, facts) -> dict:
    prompt = build_prompt(machine, prediction, task, sensors, facts)
    return {"prompt": prompt, "explanation": llm.generate(prompt, system=SYSTEM)}


def build_client_graph(cfg: dict, client: str, ids):
    if cfg["data"]["dataset"] == "cmapss":
        from fedkg.kg.build import build_cmapss_graph

        return build_cmapss_graph(client, ids)
    from fedkg.data.azure import load_tables
    from fedkg.kg.build import build_azure_graph

    return build_azure_graph(load_tables(cfg["data"]["root"]), client)


def run(cfg: dict) -> dict:
    e, task, device = cfg["explain"], task_of(cfg), get_device(cfg)
    _, heldout_name = client_names(cfg)
    data = load_client(cfg, heldout_name)
    ckpt = Path(cfg["output_root"]) / e["source_experiment"] / "model.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} not found — run `make {e['source_experiment']}` first")
    model = build_model(cfg, data.n_features)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))

    graph = build_client_graph(cfg, data.name, np.unique(data.test_ids))
    llm = get_llm(cfg["llm"])
    results = []
    for unit in e["units"]:
        i = int(np.flatnonzero(data.test_ids == unit)[-1])
        pred = float(predict(model, data.X_test[i:i + 1], task, device)[0])
        sensors = top_sensors(data.X_test[i], data.feature_names, e["top_sensors"])
        machine = f"{data.name}-unit-{unit}" if task == "regression" else str(unit)
        facts = retrieve_facts(graph, machine, [s for s, _ in sensors], max_facts=e["max_facts"])
        results.append({"machine": machine, "prediction": pred, "y_true": float(data.y_test[i]),
                        "with_kg": explain(llm, machine, pred, task, sensors, facts),
                        "without_kg": explain(llm, machine, pred, task, sensors, None)})
    (output_dir(cfg) / "explanations.json").write_text(json.dumps(results, indent=2))
    # TODO: score with/without-KG explanations (e.g. LLM-as-judge or human rating) and report here.
    metrics = {"n_explained": len(results), "llm": {k: cfg["llm"][k] for k in ("provider", "model")}}
    write_metrics(cfg, metrics)
    return {"explanations": results, **metrics}


def main(argv: list[str] | None = None) -> None:
    run(cli(__doc__.splitlines()[0], argv))


if __name__ == "__main__":
    main()
