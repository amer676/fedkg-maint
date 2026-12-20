"""Collect outputs/<experiment>_s<seed>/metrics.json into results/RESULTS.md, summary.csv and rounds.png.

Runs named azure_<experiment>_s<seed> go into a separate Azure PdM section.

    python scripts/summarize_results.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from fedkg.eval.significance import compare_predictions, paired_test

OUT, RES = Path("outputs"), Path("results")
ORDER = ["local", "centralized", "fedavg", "fedprox", "fedavg_dp"]


def load_runs() -> dict[str, list[dict]]:
    runs = defaultdict(list)
    for path in sorted(OUT.glob("*_s*/metrics.json")):
        m = re.fullmatch(r"(.+)_s(\d+)", path.parent.name)
        runs[m.group(1)].append({"seed": int(m.group(2)), "dir": path.parent, **json.loads(path.read_text())})
    return runs


def fmt(xs, d: int = 2) -> str:
    xs = np.asarray(xs, float)
    return f"{xs.mean():.{d}f} ± {xs.std(ddof=1):.{d}f}" if len(xs) > 1 else f"{xs.mean():.{d}f}"


def main() -> None:
    RES.mkdir(exist_ok=True)
    runs = load_runs()
    azure = {k[len("azure_"):]: v for k, v in runs.items() if k.startswith("azure_")}
    runs = {k: v for k, v in runs.items() if not k.startswith("azure_")}
    exps = [e for e in ORDER if e in runs] + sorted(set(runs) - set(ORDER))

    rows, lines = [], ["# Results — C-MAPSS, held-out factory FD004", ""]
    lines += ["Mean ± std over seeds. RMSE / NASA score: lower is better. Communication = total MB exchanged.", "",
              "| Experiment | Seeds | RMSE | NASA score | MAE | Communication (MB) | ε (δ=1e-5) |",
              "|---|---|---|---|---|---|---|"]
    for e in exps:
        rs = runs[e]
        h = lambda k: [r["heldout"][k] for r in rs]
        eps = [r["privacy"]["epsilon"] for r in rs if r.get("privacy")]
        comm = [r["comm_cost"]["total_mb"] for r in rs]
        lines.append(f"| {e} | {len(rs)} | {fmt(h('rmse'))} | {fmt(h('nasa_score'))} | {fmt(h('mae'))} | "
                     f"{np.mean(comm):.2f} | {fmt(eps) if eps else '—'} |")
        for r in rs:
            rows.append({"experiment": e, "seed": r["seed"], **r["heldout"], "comm_mb": r["comm_cost"]["total_mb"],
                         "epsilon": r["privacy"]["epsilon"] if r.get("privacy") else None})
    pd.DataFrame(rows).to_csv(RES / "summary.csv", index=False)

    # Significance: per-seed RMSE (paired by seed) and per-unit absolute errors (seed 0).
    lines += ["", "## Significance (FedAvg vs. each baseline)", "",
              "| Comparison | Mean RMSE diff (across seeds) | Per-unit Wilcoxon p (seed 0, n units) |", "|---|---|---|"]
    for other in [e for e in exps if e != "fedavg"]:
        if "fedavg" not in runs:
            break
        a = {r["seed"]: r for r in runs["fedavg"]}
        b = {r["seed"]: r for r in runs[other]}
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        diff = paired_test([a[s]["heldout"]["rmse"] for s in seeds], [b[s]["heldout"]["rmse"] for s in seeds])["mean_diff"]
        pa = a[seeds[0]]["dir"] / "predictions.csv"
        pb = b[seeds[0]]["dir"] / "predictions.csv"
        if not pb.exists():  # local: one model per client, compare against each
            per = [compare_predictions(pa, p) for p in sorted(b[seeds[0]]["dir"].glob("predictions_*.csv"))]
            wil = ", ".join(f"{p.stem.split('_')[1]}: {t['wilcoxon_p']:.3g}" for p, t in
                            zip(sorted(b[seeds[0]]["dir"].glob("predictions_*.csv")), per))
        else:
            t = compare_predictions(pa, pb)
            wil = f"{t['wilcoxon_p']:.3g} (n={t['n']})"
        lines.append(f"| fedavg − {other} | {diff:+.2f} | {wil} |")

    if "local" in runs:
        lines += ["", "## Local-only models, per client (held-out FD004 RMSE)", "", "| Client | RMSE | own test RMSE |",
                  "|---|---|---|"]
        for c in runs["local"][0]["per_client"]:
            lines.append(f"| {c} | {fmt([r['per_client'][c]['heldout']['rmse'] for r in runs['local']])} | "
                         f"{fmt([r['per_client'][c]['own_test']['rmse'] for r in runs['local']])} |")

    _plot_rounds(runs, [e for e in exps if runs[e][0].get("rounds")])
    lines += ["", "![Held-out RMSE per round](rounds.png)", ""]
    if azure:
        lines += _azure_section(azure)
    lines += _explain_section()
    (RES / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


def _explain_section() -> list[str]:
    """One row per explanation run (outputs/explain*/metrics.json) and KG mode."""
    runs = sorted(OUT.glob("explain*/metrics.json"))
    if not runs:
        return []
    lines = ["# Explanations — KG grounding check", "",
             "Mean per explanation. `unsupported` = KG entities named that were not in the prompt (hallucination proxy).", "",
             "| Run | LLM | Units | KG facts | Entities named | Supported | Unsupported | Grounding rate |",
             "|---|---|---|---|---|---|---|---|"]
    for path in runs:
        m = json.loads(path.read_text())
        llm = m["llm"]["provider"] + (f" ({m['llm']['model']})" if m["llm"]["provider"] != "dummy" else "")
        for mode, label in (("with_kg", "yes"), ("without_kg", "no")):
            g = m["grounding"][mode]
            lines.append(f"| {m['experiment']} | {llm} | {m['n_explained']} | {label} | {g['entities_named']:.1f} | "
                         f"{g['supported']:.1f} | {g['unsupported']:.1f} | {g['grounding_rate']:.2f} |")
    return lines + ["", "The dummy LLM echoes its prompt, so its grounding rate is 1.0 by construction.", ""]


def _azure_section(runs: dict) -> list[str]:
    """Azure PdM: failure within 24 h, held-out machine model. Higher F1 / PR-AUC is better."""
    exps = [e for e in ORDER if e in runs] + sorted(set(runs) - set(ORDER))
    first = runs[exps[0]][0]
    held = first.get("heldout_client", "the held-out model")
    lines = [f"# Results — Azure PdM, held-out machine model ({held})", "",
             "Failure within the next 24 h. Mean ± std over seeds; F1 and PR-AUC: higher is better.", "",
             "| Experiment | Seeds | F1 | PR-AUC | Positive rate | Communication (MB) |", "|---|---|---|---|---|---|"]
    for e in exps:
        rs = runs[e]
        h = lambda k: [r["heldout"][k] for r in rs]
        lines.append(f"| {e} | {len(rs)} | {fmt(h('f1'), 3)} | {fmt(h('pr_auc'), 3)} | {np.mean(h('positive_rate')):.4f} | "
                     f"{np.mean([r['comm_cost']['total_mb'] for r in rs]):.2f} |")
    if "local" in runs and runs["local"][0].get("per_client"):
        lines += ["", "Local-only models, per client (held-out F1 / own-test F1):", "", "| Client | held-out F1 | own test F1 |",
                  "|---|---|---|"]
        for c in runs["local"][0]["per_client"]:
            lines.append(f"| {c} | {fmt([r['per_client'][c]['heldout']['f1'] for r in runs['local']], 3)} | "
                         f"{fmt([r['per_client'][c]['own_test']['f1'] for r in runs['local']], 3)} |")
    return lines + [""]


def _plot_rounds(runs: dict, exps: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    for e in exps:
        curves = np.array([[p["rmse"] for p in r["rounds"]] for r in runs[e]])
        mean = curves.mean(axis=0)
        ax.plot(range(len(mean)), mean, label=e)
        ax.fill_between(range(len(mean)), curves.min(axis=0), curves.max(axis=0), alpha=0.15)
    for e, style in (("centralized", "--"), ("local", ":")):
        if e in runs:
            ax.axhline(np.mean([r["heldout"]["rmse"] for r in runs[e]]), color="grey", linestyle=style, label=f"{e} (final)")
    ax.set_xlabel("FL round")
    ax.set_ylabel("RMSE on held-out FD004 (cycles)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "rounds.png", dpi=150)


if __name__ == "__main__":
    main()
