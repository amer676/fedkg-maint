"""Figures for the report and slides -> results/figures/ (run from the repo root after the experiments)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from fedkg.data.cmapss import load_fd  # noqa: E402
from results_lib import FIG, ROOT, SHORT, Results  # noqa: E402

NAVY, INK, MUTED = "#14213D", "#1F2937", "#5B6470"
BLUE, ORANGE, GREY, TINT = "#257DE0", "#F47230", "#B8B8B8", "#EEF3F9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
R = Results()
FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print("wrote", FIG / name)


# 1 ---------------------------------------------------------------- pipeline
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.2)
ax.axis("off")


def box(x, y, w, h, title, body, edge=BLUE, fill=TINT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=7.8, color=INK, linespacing=1.35)


def arrow(x1, y1, x2, y2, text=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=7.5, color=MUTED, style="italic")


for i, fd in enumerate(["FD001", "FD002", "FD003"]):
    box(0.1, 2.95 - i * 1.25, 2.2, 1.05, f"Factory {fd}", "own data · own z-score\nLSTM, 1 local epoch")
box(3.4, 1.5, 2.2, 1.5, "Flower server", "FedAvg / FedProx\n+ DP: clip C = 5,\nGaussian noise z\n10 rounds")
for i in range(3):
    arrow(2.32, 3.45 - i * 1.25, 3.38, 2.55 - i * 0.2, "weights" if i == 0 else None)
box(6.6, 2.65, 3.2, 1.3, "Unseen factory FD004", "global model → RUL prediction\n3 most deviating sensors", ORANGE)
box(6.6, 0.7, 3.2, 1.55, "Explanation", "local KG: retrieve ≤ 12 facts\n(3 hops from machine + sensors)\nLLM: with vs. without KG facts\ngrounding check", ORANGE)
arrow(5.62, 2.5, 6.58, 3.25, "final model")
arrow(8.2, 2.63, 8.2, 2.27)
ax.text(0.1, 0.25, "Raw sensor data never leaves a factory; only model weights travel.", fontsize=8.5, color=MUTED,
        style="italic")
save(fig, "pipeline.png")

# 2 ---------------------------------------------------------------- RUL example
train, _ = load_fd(ROOT / "data" / "raw", "FD001", 125)
u = train[train.unit == 1]
fig, ax = plt.subplots(figsize=(7.5, 3.0))
ax.plot(u.cycle, u["s_11"], color=BLUE, lw=1.4, label="s_11 · HPC outlet static pressure (Ps30)")
ax.set_xlabel("cycle")
ax.set_ylabel("s_11", color=BLUE)
ax2 = ax.twinx()
ax2.plot(u.cycle, u.rul, color=ORANGE, lw=1.6, label="RUL target (capped at 125)")
ax2.set_ylabel("RUL (cycles)", color=ORANGE)
ax2.spines["right"].set_visible(True)
ax.set_title("FD001, engine 1: a degradation sensor rises as remaining useful life falls", fontsize=10, color=INK)
fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "rul_example.png", dpi=200)
plt.close(fig)

# 3 ---------------------------------------------------------------- RMSE by method
order = ["centralized", "fedprox", "fedavg", "fedavg_dp", "local"]
fig, ax = plt.subplots(figsize=(7.5, 3.2))
for i, e in enumerate(order):
    mu, sd, _ = R.m(e)
    c = BLUE if e in ("fedavg", "fedprox") else GREY
    ax.barh(i, mu, xerr=sd, color=c, height=0.6, capsize=3, ecolor=INK)
    ax.text(mu + sd + 0.8, i, f"{mu:.1f} ± {sd:.1f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(order)), [R_LABEL for R_LABEL in [SHORT[e] for e in order]])
ax.invert_yaxis()
ax.set_xlabel("RMSE on unseen factory FD004 (cycles) · lower is better")
ax.set_xlim(0, 65)
ax.grid(axis="x", alpha=0.3)
save(fig, "rmse_methods.png")

# 4 ---------------------------------------------------------------- privacy-utility
pts = [("fedavg_dp_z0.01", 0.01), ("fedavg_dp", 0.1), ("fedavg_dp_z0.5", 0.5)]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
xs = [R.eps(e) for e, _ in pts]
ys = [R.rmse(e) for e, _ in pts]
ax.plot(xs, ys, "-o", color=ORANGE, lw=1.5)
for (e, z), x, y in zip(pts, xs, ys):
    ax.annotate(f"z = {z}\nε = {x:,.0f}", (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8.5, color=INK)
ax.axhline(R.rmse("fedavg"), color=BLUE, ls="--", lw=1.2)
ax.text(25, R.rmse("fedavg") - 2.6, f"FedAvg without DP ({R.rmse('fedavg'):.1f})", color=BLUE, fontsize=8.5)
ax.axhline(R.rmse("local"), color=MUTED, ls=":", lw=1.2)
ax.text(25, R.rmse("local") + 1.2, f"local-only ({R.rmse('local'):.1f})", color=MUTED, fontsize=8.5)
ax.set_ylim(34, 88)
ax.set_xscale("log")
ax.set_xlabel("ε at δ = 1e-5 (log scale; smaller = stronger privacy)")
ax.set_ylabel("RMSE on FD004")
ax.set_xlim(20, 3e5)
ax.grid(alpha=0.3)
save(fig, "privacy_tradeoff.png")

# 5 ---------------------------------------------------------------- Azure
exps = ["local", "centralized", "fedavg", "fedprox"]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
w = 0.38
for j, (k, c) in enumerate([("f1", GREY), ("pr_auc", BLUE)]):
    mus = [R.m(e, k, azure=True)[0] for e in exps]
    sds = [R.m(e, k, azure=True)[1] for e in exps]
    ax.bar(np.arange(4) + (j - 0.5) * w, mus, w, yerr=sds, color=c, capsize=3, ecolor=INK,
           label="F1" if k == "f1" else "PR-AUC")
    for i, (v, sd) in enumerate(zip(mus, sds)):
        ax.text(i + (j - 0.5) * w, v + sd + 0.005, f"{v:.3f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(4), [SHORT[e] for e in exps])
ax.set_ylim(0.75, 1.0)
ax.set_ylabel("held-out model4 (higher is better)")
ax.legend(frameon=False, ncol=2, loc="upper left")
ax.grid(axis="y", alpha=0.3)
save(fig, "azure_results.png")

# 6 ---------------------------------------------------------------- grounding per engine
units = [e["machine"].split("-")[-1] for e in R.claude]
wk = [e["with_kg"]["grounding"]["entities_named"] for e in R.claude]
uk = [e["with_kg"]["grounding"]["unsupported"] for e in R.claude]
nk = [e["without_kg"]["grounding"]["entities_named"] for e in R.claude]
fig, ax = plt.subplots(figsize=(7.5, 3.0))
x = np.arange(len(units))
ax.bar(x - 0.2, np.array(wk) - np.array(uk), 0.4, color=BLUE, label="with KG: supported")
ax.bar(x - 0.2, uk, 0.4, bottom=np.array(wk) - np.array(uk), color=ORANGE, label="with KG: unsupported")
ax.bar(x + 0.2, nk, 0.4, color=GREY, label="without KG")
ax.set_xticks(x, [f"unit {u}" for u in units], fontsize=8)
ax.set_ylabel("KG entities named")
ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.15))
ax.grid(axis="y", alpha=0.3)
save(fig, "grounding.png")
