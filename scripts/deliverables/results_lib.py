"""Read every number the slides, report and discussion guide use from outputs/ (run from the repo root).

outputs/<exp>_s<seed>/metrics.json        C-MAPSS runs (local, centralized, fedavg, fedprox, fedavg_dp, DP sweep)
outputs/azure_<exp>_s<seed>/metrics.json  Azure PdM runs
outputs/explain*/                         explanation runs (dummy and Claude)
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from fedkg.eval.significance import compare_predictions

ROOT = Path(__file__).resolve().parents[2]
OUT, RES = ROOT / "outputs", ROOT / "results"
FIG = RES / "figures"
DELIV = ROOT.parent / "Deliverables"

LABEL = {"local": "Local-only", "centralized": "Centralized", "fedavg": "FedAvg", "fedprox": "FedProx (μ = 0.01)",
         "fedavg_dp": "FedAvg + DP (z = 0.1)", "fedavg_dp_z0.01": "FedAvg + DP (z = 0.01)",
         "fedavg_dp_z0.5": "FedAvg + DP (z = 0.5)"}
SHORT = {"local": "Local-only", "centralized": "Centralized", "fedavg": "FedAvg", "fedprox": "FedProx",
         "fedavg_dp": "FedAvg+DP", "fedavg_dp_z0.01": "DP z=0.01", "fedavg_dp_z0.5": "DP z=0.5"}


def _load(prefix_filter):
    runs = defaultdict(list)
    for path in sorted(OUT.glob("*_s*/metrics.json")):
        m = re.fullmatch(r"(.+)_s(\d+)", path.parent.name)
        name = m.group(1)
        if not prefix_filter(name):
            continue
        runs[name].append({"seed": int(m.group(2)), "dir": path.parent, **json.loads(path.read_text())})
    for v in runs.values():
        v.sort(key=lambda r: r["seed"])
    return runs


class Results:
    def __init__(self):
        self.c = _load(lambda n: not n.startswith("azure_"))
        self.a = {k[len("azure_"):]: v for k, v in _load(lambda n: n.startswith("azure_")).items()}
        self.explain = {p.parent.name: json.loads(p.read_text()) for p in sorted(OUT.glob("explain*/metrics.json"))}
        self.claude = json.loads((OUT / "explain_claude" / "explanations.json").read_text())

    # ---------------------------------------------------------------- C-MAPSS
    def m(self, exp, key="rmse", azure=False):
        rs = (self.a if azure else self.c)[exp]
        xs = np.array([r["heldout"][key] for r in rs], float)
        return xs.mean(), (xs.std(ddof=1) if len(xs) > 1 else 0.0), len(xs)

    def f(self, exp, key="rmse", d=2, azure=False):
        mu, sd, n = self.m(exp, key, azure)
        return f"{mu:.{d}f} ± {sd:.{d}f}" if n > 1 else f"{mu:.{d}f}"

    def rmse(self, exp):
        return self.m(exp)[0]

    def eps(self, exp):
        return self.c[exp][0]["privacy"]["epsilon"]

    def comm_mb(self, exp, azure=False):
        return (self.a if azure else self.c)[exp][0]["comm_cost"]["total_mb"]

    def model_bytes(self, azure=False):
        return (self.a if azure else self.c)["fedavg"][0]["comm_cost"]["model_bytes"]

    def gap_closed(self, exp):
        lo, hi = self.rmse("local"), self.rmse("centralized")
        return (lo - self.rmse(exp)) / (lo - hi)

    def wilcoxon(self, a, b):
        """Per-engine Wilcoxon p (seed 0). For local: one p per client model."""
        pa = self.c[a][0]["dir"] / "predictions.csv"
        db = self.c[b][0]["dir"]
        if (db / "predictions.csv").exists():
            t = compare_predictions(pa, db / "predictions.csv")
            return t["wilcoxon_p"], t["n"]
        return {p.stem.split("_")[1]: compare_predictions(pa, p)["wilcoxon_p"]
                for p in sorted(db.glob("predictions_*.csv"))}, None

    def local_clients(self):
        rs = self.c["local"]
        out = {}
        for cl in rs[0]["per_client"]:
            h = np.array([r["per_client"][cl]["heldout"]["rmse"] for r in rs])
            o = np.array([r["per_client"][cl]["own_test"]["rmse"] for r in rs])
            out[cl] = (h.mean(), h.std(ddof=1), o.mean(), o.std(ddof=1))
        return out

    def rounds(self, exp):
        return np.array([[p["rmse"] for p in r["rounds"]] for r in self.c[exp]])

    def plateau_round(self, exp, tol=2.0):
        mean = self.rounds(exp).mean(0)
        return int(np.argmax(mean <= mean[-1] + tol))

    # ---------------------------------------------------------------- Azure
    def azure_local_clients(self):
        rs = self.a["local"]
        return {cl: (np.mean([r["per_client"][cl]["heldout"]["f1"] for r in rs]),
                     np.mean([r["per_client"][cl]["own_test"]["f1"] for r in rs])) for cl in rs[0]["per_client"]}

    # ---------------------------------------------------------------- explanations
    def g(self, run="explain_claude", mode="with_kg"):
        return self.explain[run]["grounding"][mode]

    def unsupported_total(self):
        return sum(e["with_kg"]["grounding"]["unsupported"] for e in self.claude), \
            sum(e["with_kg"]["grounding"]["entities_named"] for e in self.claude)
