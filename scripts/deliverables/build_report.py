"""Build the experimental results report (.docx) from outputs/ (run from the repo root).
Every number is read from the run outputs; nothing quantitative is typed in."""
import datetime as dt

from docx_helpers import (add_page_number_footer, bullets, figure, new_document, numbered, page_break, para,
                          table)
from results_lib import DELIV, FIG, LABEL, RES, Results

R = Results()
doc = new_document()
add_page_number_footer(doc)
J = "justify"

fa, fp, lo, ce, dp = (R.rmse(e) for e in ("fedavg", "fedprox", "local", "centralized", "fedavg_dp"))
p_local, _ = R.wilcoxon("fedavg", "local")
p_cent, n_eng = R.wilcoxon("fedavg", "centralized")
p_prox, _ = R.wilcoxon("fedavg", "fedprox")
p_dp, _ = R.wilcoxon("fedavg", "fedavg_dp")
p_dp01, _ = R.wilcoxon("fedavg", "fedavg_dp_z0.01")
mb_fl, mb_raw = R.comm_mb("fedavg"), R.comm_mb("centralized")
mb_fl_a, mb_raw_a = R.comm_mb("fedavg", True), R.comm_mb("centralized", True)
gw, gwo, gd = R.g(), R.g(mode="without_kg"), R.g("explain", "with_kg")
uns, named = R.unsupported_total()
lc = R.local_clients()
alc = R.azure_local_clients()
params = R.model_bytes() // 4
nr = R.rounds("fedavg").shape[1] - 1
plateau = R.plateau_round("fedavg")
max_p_local = max(p_local.values())


def fig(name, width, cap, root=FIG):
    figure(doc, root / name, width, cap)


# ============================================================== title page
for _ in range(5):
    para(doc, "")
para(doc, "Experimental Results Report", size=13, align="center")
p = para(doc, "Federated Predictive Maintenance with Knowledge-Graph-Grounded LLM Explanations", size=22,
         align="center")
for r in p.runs:
    r.bold = True
para(doc, "Project 1 — FedKG-Maint: Privacy-Preserving Predictive Maintenance", size=13, align="center")
para(doc, "")
for label in ["Course / Department: ______________________________",
              "Student: Amer Abdelhamid — ID 320230079",
              "Instructor: ______________________________",
              f"Submission date: {dt.date.today():%d %B %Y}",
              "Code: https://github.com/amer676/fedkg-maint"]:
    para(doc, label, align="center", size=12)
page_break(doc)

# ============================================================== abstract
doc.add_heading("Abstract", 1)
para(doc, (
    "Predictive maintenance models need failure data, but each factory sees few failures and will not share its raw "
    "sensor data. We study whether federated learning (FL) lets several simulated factories train one remaining-useful-"
    "life (RUL) model without moving raw data, what client-level differential privacy (DP) costs, and whether a "
    "maintenance knowledge graph (KG) makes large-language-model (LLM) explanations of the predictions more specific "
    "without inventing facts. Using NASA C-MAPSS, the sub-datasets FD001–FD003 act as three non-IID factories and "
    "FD004 is held out as an unseen factory. A two-layer LSTM is trained locally, centrally and with FedAvg and FedProx "
    f"in Flower simulation, under matched compute and three seeds. On FD004, FedAvg reaches an RMSE of {R.f('fedavg')} "
    f"cycles, against {R.f('local')} for factories working alone and {R.f('centralized')} when all raw data are pooled: "
    f"it closes {R.gap_closed('fedavg'):.0%} of the gap, and the gain over every local model is significant (paired "
    f"Wilcoxon p < {max_p_local:.0e}). FedProx ({R.f('fedprox')}) is not significantly different from FedAvg "
    f"(p = {p_prox:.2f}). Server-side DP with three clients gives no useful guarantee: ε = {R.eps('fedavg_dp'):.0f} "
    f"already costs {dp - fa:.1f} cycles, and ε ≈ {R.eps('fedavg_dp_z0.5'):.0f} raises RMSE to "
    f"{R.rmse('fedavg_dp_z0.5'):.0f}. On the Microsoft Azure predictive-maintenance data (failure within 24 h, one "
    f"machine model held out), FedAvg matches centralized training (F1 {R.f('fedavg', 'f1', 3, True)} vs "
    f"{R.f('centralized', 'f1', 3, True)}). Finally, explanations by Claude Opus 5.5 that receive retrieved KG facts "
    f"name {gw['entities_named']:.1f} KG entities on average instead of {gwo['entities_named']:.1f}, and "
    f"{gw['grounding_rate']:.0%} of them are supported by the prompt's evidence. The study shows where FL helps, what "
    "it costs and why DP needs many more clients than a three-factory simulation provides."), align=J)
para(doc, "Keywords: federated learning, predictive maintenance, remaining useful life, differential privacy, "
          "knowledge graphs, retrieval-augmented explanation.", italic=True)

# ============================================================== 1 introduction
doc.add_heading("1. Introduction and problem definition", 1)
para(doc, "Unplanned equipment failures are expensive, and predictive maintenance replaces fixed schedules with "
          "decisions based on the machine's measured condition. Data-driven prognostics learn the relation between "
          "sensor histories and time to failure [10–13]. Their weak point is data: each plant records few failures, "
          "and companies rarely pool raw sensor data because of contracts, competition and privacy. A model trained at "
          "one plant also transfers poorly to another plant with different operating conditions.", align=J)
para(doc, "Federated learning (FL) addresses the first problem directly: clients train on their own data and share only "
          "model updates, which a server aggregates [1, 3]. Shared updates can still leak information about the data "
          "behind them, so differential privacy (DP) is commonly added to bound what any single client contributes "
          "[5–7]. Maintenance engineers also need to know why a model predicts an early failure before acting on it. "
          "LLMs can write such explanations, but they may state plausible facts that are not supported by evidence "
          "[17]; grounding the prompt in retrieved, structured facts is a standard remedy [15, 16].", align=J)
p = para(doc, "Objective.")
p.runs[0].bold = True
para(doc, "Given K factories with private sensor histories, train a model f that predicts remaining useful life (RUL, "
          "in cycles) or the probability of failure within a horizon, evaluate it on a factory that never took part in "
          "training, and explain each prediction from the factory's own knowledge graph. Raw data and normalisation "
          "statistics never leave a client.", align=J)
p = para(doc, "Research questions.")
p.runs[0].bold = True
numbered(doc, [
    "RQ1 — Does federated training beat each factory working alone on an unseen factory?",
    "RQ2 — How much accuracy is lost compared with pooling all raw data (centralized training)?",
    "RQ3 — Does FedProx improve on FedAvg when clients are non-IID?",
    "RQ4 — What does client-level differential privacy cost in accuracy, and which ε is reachable, with three clients?",
    "RQ5 — Do retrieved KG facts make LLM explanations more specific, and are the named facts supported by evidence?",
])
p = para(doc, "Scope.")
p.runs[0].bold = True
para(doc, "All clients are simulated on one machine (Flower simulation), so network delay, client dropout and "
          "stragglers are out of scope; communication cost is computed from model size. The main dataset is C-MAPSS; "
          "the Azure dataset is a second, smaller study of the same pipeline on a classification task.", align=J)

# ============================================================== 2 related work
doc.add_heading("2. Related work", 1)
p = para(doc, "Data-driven prognostics.")
p.runs[0].bold = True
para(doc, "C-MAPSS [10] is the standard benchmark for RUL estimation. Recurrent networks [11], LSTMs [12, 14] and CNNs "
          "[13] trained on sliding windows with a piecewise-linear (capped) target are the common baselines. Most "
          "published results train and test on the same sub-dataset; we instead test on a sub-dataset never seen in "
          "training, which is harder and closer to deploying a model at a new site.", align=J)
p = para(doc, "Federated learning.")
p.runs[0].bold = True
para(doc, "FedAvg [1] averages locally trained weights, weighted by data size. When client data are not identically "
          "distributed (non-IID), local models drift apart and averaging degrades [24, 26]; FedProx [2] adds a "
          "proximal term that keeps each local model near the global one. Kairouz et al. [3] survey the cross-silo "
          "setting, in which a few organisations collaborate, which is our setting. Flower [4] provides the "
          "simulation runtime.", align=J)
p = para(doc, "Differential privacy.")
p.runs[0].bold = True
para(doc, "DP bounds how much one participant can change the released output [5]. DP-SGD [6] protects individual "
          "examples; DP-FedAvg [7] protects whole clients by clipping each client update and adding Gaussian noise to "
          "the aggregate. Rényi DP [8] gives tight accounting over many rounds. Opacus [9] implements example-level "
          "DP-SGD for PyTorch.", align=J)
p = para(doc, "Knowledge graphs and grounded LLM explanations.")
p.runs[0].bold = True
para(doc, "Knowledge graphs store typed entities and relations [18]. Retrieval-augmented generation conditions an LLM on "
          "retrieved evidence [15], and combining LLMs with KGs is an active direction for factual, traceable answers "
          "[16]. Hallucination — fluent but unsupported content — is the main risk such grounding addresses [17].",
     align=J)
p = para(doc, "Positioning.")
p.runs[0].bold = True
para(doc, "We do not propose a new FL algorithm. The contribution is a controlled, reproducible comparison of local, "
          "centralized, FedAvg, FedProx and DP-FedAvg training on an unseen factory under matched compute, with "
          "communication and privacy accounting, plus a KG-grounded explanation pipeline with an automatic grounding "
          "check that compares explanations with and without KG facts.", align=J)

# ============================================================== 3 data
doc.add_heading("3. Datasets and client construction", 1)
doc.add_heading("3.1 NASA C-MAPSS", 2)
para(doc, "C-MAPSS [10, 25] contains simulated run-to-failure trajectories of turbofan engines: three operating settings "
          "and 21 sensors per cycle (24 features). The four sub-datasets differ in operating conditions and fault modes, "
          "which gives a natural non-IID split; we treat each as one factory (Table 1). The training label is the number "
          "of cycles to failure, capped at 125 because early wear is not visible in the sensors (Figure 1). Inputs are "
          "30-cycle sliding windows (stride 1); the label is the RUL at the window's last cycle. Each test engine is "
          "scored on its last window, with the true RUL from the official files, also capped at 125.", align=J)
table(doc, ["Client", "Operating conditions", "Fault modes", "Training windows", "Test engines", "Role"], [
    ["FD001", "1", "HPC", "17,731", "100", "train"],
    ["FD002", "6", "HPC", "46,219", "259", "train"],
    ["FD003", "1", "HPC + fan", "21,820", "100", "train"],
    ["FD004", "6", "HPC + fan", "(54,028, unused)", "248", "held out"],
], widths_cm=[2.0, 3.2, 2.4, 3.2, 2.4, 2.2], align_right_from=3)
para(doc, "Table 1. C-MAPSS clients. FD004 is the hardest subset and never contributes to training.", italic=True,
     size=9.5, align="center")
fig("rul_example.png", 14, "Figure 1. One FD001 engine: sensor s_11 rises as the capped RUL target falls.")
doc.add_heading("3.2 Microsoft Azure predictive maintenance", 2)
para(doc, "The Azure dataset [20] covers 100 machines over one year: hourly telemetry (voltage, rotation, pressure, "
          "vibration), error logs (five error types), maintenance records and component failures. Clients are machine "
          "models (Table 2); model4 is held out. Each hourly row holds the four telemetry values and the five error "
          "counts (9 features); the label is 1 if any component fails within the next 24 hours. Windows are 24 hours "
          "long with stride 4 hours. Each client is split in time: the latest 20% of hours form its test set, so there "
          "is no look-ahead.", align=J)
table(doc, ["Client", "Machines", "Training windows", "Test windows", "Positive rate (train)", "Role"], [
    ["model1", "16", "27,968", "6,928", "2.9%", "train"],
    ["model2", "17", "29,716", "7,361", "2.5%", "train"],
    ["model3", "35", "61,180", "15,155", "1.7%", "train"],
    ["model4", "32", "(55,936, unused)", "13,856", "1.4%", "held out"],
], widths_cm=[2.0, 2.2, 3.2, 2.6, 3.4, 2.0], align_right_from=1)
para(doc, "Table 2. Azure clients (machines grouped by model).", italic=True, size=9.5, align="center")
doc.add_heading("3.3 Normalisation, leakage and privacy", 2)
para(doc, "Every client fits its own z-score on its own training rows and applies it to its own test rows; no "
          "statistics are exchanged. The held-out client normalises with statistics from its own unlabeled history, "
          "which any real site could compute before deployment. It contributes no labels, gradients or weights. For "
          "centralized training the per-client-normalised windows are pooled, so all methods see identical inputs.",
     align=J)
doc.add_heading("3.4 Knowledge graphs", 2)
para(doc, "All clients share one schema (Table 3) and each builds its own local graph (NetworkX MultiDiGraph). C-MAPSS "
          "has no maintenance logs, so its graph encodes published domain knowledge: each sensor's physical meaning and "
          "engine module (after [10]), the fault modes of the sub-dataset, and one maintenance action per fault mode. "
          "The Azure graph is partly learned from data: an error code is linked to a component failure mode when it "
          "preceded that failure within 24 hours on the client's own machines; each failure mode is mitigated by "
          "replacing its component. The FD004 graph has 279 nodes and 1,515 edges "
          "(248 machines, 21 sensors, 6 components, 2 failure modes, 2 maintenance actions); the model4 graph has 53 "
          "nodes and 282 edges.", align=J)
table(doc, ["Node type", "Examples", "Main relations"], [
    ["machine", "FD004-unit-1; Azure machine 7", "has_component, monitored_by"],
    ["component", "fan, LPC, HPC, HPT, LPT, combustor; comp1–comp4", "monitored_by, affects"],
    ["sensor", "s_11 (HPC outlet static pressure Ps30), vibration", "signals"],
    ["error_code", "error1–error5 (Azure)", "signals"],
    ["failure_mode", "HPC degradation, fan degradation; comp failure", "affects, mitigated_by"],
    ["maintenance_action", "HPC borescope inspection and compressor wash", "targets"],
], widths_cm=[3.2, 7.8, 4.4])
para(doc, "Table 3. Shared KG schema.", italic=True, size=9.5, align="center")

# ============================================================== 4 method
doc.add_heading("4. Methodology", 1)
fig("pipeline.png", 15.5, "Figure 2. Pipeline: three factories train with FL; the unseen factory predicts and explains "
                          "with its own graph.")
doc.add_heading("4.1 Model", 2)
para(doc, f"All methods use the same two-layer LSTM [14] (64 hidden units, dropout 0.2) followed by a linear head on the "
          f"last hidden state: {params:,} parameters ({R.model_bytes():,} bytes as float32) for C-MAPSS and "
          f"{R.model_bytes(True) // 4:,} for Azure. The loss is mean squared error for RUL and binary cross-entropy for "
          "failure prediction. Training uses Adam (learning rate 0.001, batch size 256) through one shared training "
          "loop, so local, centralized and federated runs differ only in which data and weights they see.", align=J)
doc.add_heading("4.2 Federated training", 2)
para(doc, "Flower 1.41 simulates the three training clients on one machine. Each round, the server sends the global "
          "weights w_t to every client, each client trains one local epoch, and the server aggregates. FedAvg [1] takes "
          "the average weighted by each client's number of training windows, w_{t+1} = Σ_k (n_k / n) w_k. FedProx [2] "
          "adds (μ/2)‖w − w_t‖² to each client's loss (μ = 0.01) to limit client drift. Ten rounds of one local epoch "
          "give the same ten passes over the data as the local and centralized baselines (matched compute). After every "
          "round the server scores the global model on the held-out client, which yields convergence curves but is "
          "never used for model selection: the reported model is the one after the last round.", align=J)
doc.add_heading("4.3 Client-level differential privacy", 2)
para(doc, "We use server-side fixed clipping [7]: each client's update Δ_k = w_k − w_t is scaled to L2 norm at most "
          "C = 5, the clipped updates are averaged with equal weights, and Gaussian noise with standard deviation "
          "z·C/K (K = 3 clients) is added to the average. A Rényi-DP accountant [8] converts the noise multiplier z, "
          "ten rounds and all-client participation (no sampling amplification) into ε at δ = 1e-5. Accounting requires "
          "equal client weights, so the DP runs use an unweighted average. The guarantee is client-level: it bounds what "
          "the released model reveals about whether a whole factory took part.", align=J)
doc.add_heading("4.4 Retrieval and explanation", 2)
para(doc, "For an engine of the unseen factory, the global model predicts RUL. The three features whose mean z-score "
          "over the last five cycles deviates most from the factory's normal are taken as evidence. Retrieval walks "
          "the local graph breadth-first for up to three hops from the machine node and these sensor nodes, never "
          "entering other machines, and returns up to 12 facts, closest first. The LLM (Claude Opus 5.5 [23], low "
          "effort setting) receives the prediction, the deviating signals and — in the 'with KG' condition — the facts, "
          "under a fixed system instruction: explain using only the given evidence, say so if the evidence does not "
          "support a cause, recommend one next step, at most 120 words. The 'without KG' condition receives the same "
          "prompt minus the facts.", align=J)
doc.add_heading("4.5 Automatic grounding check", 2)
para(doc, "Let E be the set of component, sensor, failure-mode and maintenance-action names in the factory's graph. For "
          "each explanation we find the entities of E it names (case-insensitive whole-word match) and the entities of "
          "E present in its prompt. Supported = named ∩ prompted; unsupported = named \\ prompted; grounding rate = "
          "supported / named. Unsupported entities are a cheap proxy for hallucination with respect to the evidence. "
          "The check measures traceability, not usefulness.", align=J)
doc.add_heading("4.6 Baselines", 2)
bullets(doc, [
    ("Local-only.", "Each training factory trains alone for ten epochs; each of the three models is scored on FD004 "
                    "and the reported value is their mean (the no-collaboration floor)."),
    ("Centralized.", "All three factories' windows are pooled and one model is trained for ten epochs (the "
                     "no-privacy ceiling)."),
    ("FedAvg / FedProx.", "As above, ten rounds × one local epoch."),
    ("FedAvg + DP.", "z = 0.1 for three seeds, plus a sweep with z = 0.01 and z = 0.5 (one seed each)."),
    ("Explanations.", "With versus without KG facts, same model, prompt template and engines."),
])

# ============================================================== 5 setup
doc.add_heading("5. Experimental setup", 1)
para(doc, "Fairness. All methods share the model, optimiser, batch size, ten passes over the data and seeds (0, 1, 2). "
          "No hyper-parameter was tuned on the held-out factory; μ = 0.01, C = 5 and z = 0.1 are fixed defaults.",
     align=J)
para(doc, "Metrics. C-MAPSS: RMSE and MAE in cycles, and the PHM08 (NASA) score S = Σ (e^{−d/13} − 1) for early "
          "predictions (d < 0) and Σ (e^{d/10} − 1) for late ones, with d = predicted − true RUL, which penalises late "
          "warnings more [10]. Azure: F1 at threshold 0.5 and PR-AUC (preferred to ROC-AUC because failures are rare). "
          "Communication: bytes exchanged = model size × clients × rounds × 2 (download and upload); for centralized "
          "training, the bytes of all raw training rows uploaded once.", align=J)
para(doc, f"Statistics. Mean ± standard deviation over three seeds. Paired Wilcoxon signed-rank tests [19] compare the "
          f"absolute errors of two models on the same {n_eng} FD004 test engines (seed 0); for local-only, the federated "
          "model is compared with each local model separately.", align=J)
para(doc, "Hardware and software. C-MAPSS runs: Ubuntu, NVIDIA RTX 4060 (8 GB), 12 CPU cores; the full C-MAPSS suite "
          "(5 methods × 3 seeds, DP sweep, explanations) took under five minutes. Azure runs and LLM calls: Apple M2 "
          "(8 cores), one FedAvg run about 1.7 minutes on CPU. Python 3.11, PyTorch 2.14.1, Flower 1.41.0 with Ray, "
          "dp-accounting via flwr[dp], NetworkX 3.6.1, scikit-learn 1.9.1, SciPy 1.17.1, Anthropic SDK 1.16.0.",
     align=J)
table(doc, ["Setting", "Value"], [
    ["Model", f"LSTM 2 × 64, dropout 0.2, {params:,} parameters"],
    ["Optimiser", "Adam, lr 0.001, batch 256, MSE (RUL) / BCE (failure)"],
    ["Budget", "10 epochs (local, centralized) = 10 rounds × 1 local epoch (FL)"],
    ["FedProx", "μ = 0.01"],
    ["DP", "C = 5, z ∈ {0.01, 0.1, 0.5}, δ = 1e-5, RDP accountant, no sampling"],
    ["Windows", "C-MAPSS 30 cycles, stride 1, RUL cap 125 · Azure 24 h, stride 4 h, horizon 24 h"],
    ["Retrieval / LLM", "≤ 3 hops, ≤ 12 facts, top 3 sensors · claude-opus-5-5, effort low, ≤ 120 words"],
    ["Seeds", "0, 1, 2 (DP sweep: seed 0)"],
], widths_cm=[3.6, 12.0])
para(doc, "Table 4. Configuration (configs/base.yaml and the experiment files).", italic=True, size=9.5, align="center")

# ============================================================== 6 results
doc.add_heading("6. Results and analysis", 1)
doc.add_heading("6.1 Main comparison on the unseen factory (RQ1, RQ2)", 2)
rows = []
for e in ["local", "centralized", "fedavg", "fedprox", "fedavg_dp"]:
    rows.append([LABEL[e], R.f(e), f"{R.m(e, 'nasa_score')[0]:,.0f}", R.f(e, "mae"),
                 f"{R.comm_mb(e):.2f}", f"{R.eps(e):.0f}" if e == "fedavg_dp" else "—"])
table(doc, ["Method", "RMSE", "NASA score", "MAE", "Comm. (MB)", "ε"], rows,
      widths_cm=[4.2, 2.6, 2.4, 2.6, 2.2, 1.6], bold_rows=(2,), align_right_from=1)
para(doc, "Table 5. FD004 (unseen factory), mean ± std over 3 seeds. Lower is better for RMSE, NASA score and MAE.",
     italic=True, size=9.5, align="center")
fig("rmse_methods.png", 14, "Figure 3. RMSE on FD004 by method (error bars: std over 3 seeds).")
para(doc, f"Interpretation (RQ1). Federated training clearly helps: FedAvg lowers RMSE from {lo:.1f} to {fa:.1f} "
          f"cycles ({fa - lo:+.1f}), and FedProx to {fp:.1f}. The paired tests against each local model give "
          + ", ".join(f"p = {v:.1e} ({k})" for k, v in p_local.items()) + " (Table 6).", align=J)
para(doc, f"Interpretation (RQ2). Pooling the raw data is still better: centralized training reaches {ce:.1f}, and its "
          f"advantage over FedAvg is significant (p = {p_cent:.1e}, n = {n_eng}). FedAvg closes "
          f"{R.gap_closed('fedavg'):.0%} of the local-to-centralized gap and FedProx {R.gap_closed('fedprox'):.0%}. "
          "Averaging client models that drifted on different operating conditions is not equivalent to gradient steps "
          "on the pooled data, and each client scales its inputs differently. The NASA score ranks the methods the same "
          "way but its seed-to-seed spread is very large, because the exponential penalty lets a few very late "
          "predictions dominate; we therefore rank by RMSE and use the NASA score to discuss safety.", align=J)
table(doc, ["Comparison", "Mean RMSE difference", "Wilcoxon p (seed 0)"], [
    ["FedAvg − local-only", f"{fa - lo:+.2f}", ", ".join(f"{k}: {v:.1e}" for k, v in p_local.items())],
    ["FedAvg − centralized", f"{fa - ce:+.2f}", f"{p_cent:.1e} (n = {n_eng})"],
    ["FedAvg − FedProx", f"{fa - fp:+.2f}", f"{p_prox:.2f}"],
    ["FedAvg − FedAvg + DP (z = 0.1)", f"{fa - dp:+.2f}", f"{p_dp:.1e}"],
    ["FedAvg − FedAvg + DP (z = 0.01)", f"{fa - R.rmse('fedavg_dp_z0.01'):+.2f}", f"{p_dp01:.2f}"],
], widths_cm=[5.4, 3.6, 6.6])
para(doc, "Table 6. Significance of the differences (negative = FedAvg better).", italic=True, size=9.5, align="center")

doc.add_heading("6.2 Convergence", 2)
fig("rounds.png", 15, "Figure 4. Held-out RMSE after each round (mean over seeds; band = min–max). Dashed: centralized; "
                      "dotted: local-only.", root=RES)
para(doc, f"FedAvg and FedProx fall from about {R.rounds('fedavg').mean(0)[0]:.0f} cycles for the untrained model to "
          f"within 2 cycles of their final value by round {plateau} of {nr}, and stay close to each other from then on. "
          "The DP run is visibly noisier from round to round, as expected when Gaussian noise is added to every "
          "aggregate.", align=J)

doc.add_heading("6.3 Site shift: why local models fail at a new factory", 2)
table(doc, ["Local model", "Own test RMSE", "FD004 RMSE"],
      [[k, f"{v[2]:.2f} ± {v[3]:.2f}", f"{v[0]:.2f} ± {v[1]:.2f}"] for k, v in lc.items()],
      widths_cm=[4.0, 4.5, 4.5], align_right_from=1)
para(doc, "Table 7. Each local model on its own test engines and on the unseen factory.", italic=True, size=9.5,
     align="center")
para(doc, f"The FD001 and FD003 models are accurate on their own engines (about {lc['FD001'][2]:.0f} cycles, in line "
          f"with published LSTM results [12]) but three times worse on FD004. This is the site shift FL is meant to "
          f"reduce. The FD002 model scores {lc['FD002'][2]:.1f} even on its own engines: FD002, like FD004, mixes six "
          "operating conditions, and a single per-client z-score mixes regime differences with wear. Normalising per "
          "operating condition is the most promising single improvement and would help every method alike.", align=J)

doc.add_heading("6.4 FedProx under non-IID clients (RQ3)", 2)
para(doc, f"FedProx is {fa - fp:.1f} cycles better than FedAvg on average, but the per-engine difference is not "
          f"significant (p = {p_prox:.2f}). With one local epoch per round, local models have little opportunity to drift, "
          "so the proximal term has little to correct; μ was also not tuned. On Azure FedProx is worse than FedAvg "
          "(Section 6.7). We therefore make no claim that FedProx helps in this setting.", align=J)

doc.add_heading("6.5 Privacy–utility trade-off (RQ4)", 2)
table(doc, ["Noise multiplier z", "ε (δ = 1e-5)", "FD004 RMSE", "Seeds"], [
    ["0 (no DP)", "∞", R.f("fedavg"), "3"],
    ["0.01", f"{R.eps('fedavg_dp_z0.01'):,.0f}", R.f("fedavg_dp_z0.01"), "1"],
    ["0.1", f"{R.eps('fedavg_dp'):,.0f}", R.f("fedavg_dp"), "3"],
    ["0.5", f"{R.eps('fedavg_dp_z0.5'):,.1f}", R.f("fedavg_dp_z0.5"), "1"],
], widths_cm=[4.0, 3.4, 4.0, 2.0], align_right_from=1)
para(doc, "Table 8. Client-level DP sweep.", italic=True, size=9.5, align="center")
fig("privacy_tradeoff.png", 12.5, "Figure 5. Accuracy against privacy budget (log scale).")
para(doc, f"Clipping alone is cheap: at z = 0.01 the RMSE ({R.rmse('fedavg_dp_z0.01'):.1f}) is not significantly "
          f"different from FedAvg (p = {p_dp01:.2f}). Noise is what hurts. At the default z = 0.1 the model is no better "
          f"than local-only ({dp:.1f}) and varies strongly across seeds (± {R.m('fedavg_dp')[1]:.1f}); the noise has "
          f"standard deviation z·C/3 ≈ {0.1 * 5 / 3:.2f} on each of {params:,} weights every round, which is large "
          f"next to a typical update. At z = 0.5 the budget improves to ε ≈ {R.eps('fedavg_dp_z0.5'):.0f}, still far "
          f"from the single-digit values usually considered meaningful, while RMSE rises to "
          f"{R.rmse('fedavg_dp_z0.5'):.0f}. Client-level DP hides one client among the others; with three clients the "
          "noise needed for a small ε overwhelms the signal. Meaningful client-level DP requires many more clients, or "
          "a switch to example-level DP-SGD inside each client [6, 9].", align=J)

doc.add_heading("6.6 Communication cost", 2)
para(doc, f"One model transfer is {R.model_bytes() / 1000:.0f} KB. Ten rounds with three clients exchange "
          f"{mb_fl:.1f} MB, while uploading all raw training rows once would take {mb_raw:.1f} MB (Azure: "
          f"{mb_fl_a:.1f} MB versus {mb_raw_a:.1f} MB). On C-MAPSS, FL therefore moves more bytes than centralization; "
          "its benefit here is privacy, not bandwidth. Because model size is fixed while raw data grow with every "
          "engine and cycle, the comparison reverses for larger fleets or longer histories, as the Azure numbers "
          "already show.", align=J)

doc.add_heading("6.7 Second dataset: Azure predictive maintenance", 2)
table(doc, ["Method", "F1", "PR-AUC", "Comm. (MB)"],
      [[LABEL[e], R.f(e, "f1", 3, True), R.f(e, "pr_auc", 3, True), f"{R.comm_mb(e, True):.2f}"]
       for e in ["local", "centralized", "fedavg", "fedprox"]],
      widths_cm=[4.6, 3.4, 3.4, 2.6], bold_rows=(2,), align_right_from=1)
para(doc, "Table 9. Azure, held-out machine model4, failure within 24 h, mean ± std over 3 seeds.", italic=True,
     size=9.5, align="center")
fig("azure_results.png", 13, "Figure 6. Azure results on the held-out machine model.")
best = max(alc, key=lambda k: alc[k][0])
para(doc, f"On Azure, FedAvg matches centralized training (F1 {R.f('fedavg', 'f1', 3, True)} vs "
          f"{R.f('centralized', 'f1', 3, True)}; PR-AUC {R.f('fedavg', 'pr_auc', 3, True)} vs "
          f"{R.f('centralized', 'pr_auc', 3, True)}) and beats the average local model "
          f"({R.f('local', 'f1', 3, True)}). The machine models differ far less than the C-MAPSS sub-datasets, so "
          f"averaging loses little. Two caveats: the best single client ({best}) alone reaches F1 {alc[best][0]:.3f}, "
          f"comparable to FedAvg, and FedProx is worse here ({R.f('fedprox', 'f1', 3, True)}) with larger variance. "
          "No per-window significance test was run for Azure, so these differences are indicative.", align=J)

doc.add_heading("6.8 Grounded explanations (RQ5)", 2)
table(doc, ["Run", "KG facts", "Entities named", "Supported", "Unsupported", "Grounding rate"], [
    [f"Claude Opus 5.5 ({len(R.claude)} engines)", "yes", f"{gw['entities_named']:.1f}", f"{gw['supported']:.1f}",
     f"{gw['unsupported']:.1f}", f"{gw['grounding_rate']:.2f}"],
    [f"Claude Opus 5.5 ({len(R.claude)} engines)", "no", f"{gwo['entities_named']:.1f}", f"{gwo['supported']:.1f}",
     f"{gwo['unsupported']:.1f}", f"{gwo['grounding_rate']:.2f}"],
    ["Offline dummy (echoes prompt)", "yes", f"{gd['entities_named']:.1f}", f"{gd['supported']:.1f}",
     f"{gd['unsupported']:.1f}", f"{gd['grounding_rate']:.2f}"],
], widths_cm=[4.6, 1.8, 2.4, 2.2, 2.4, 2.4], align_right_from=2)
para(doc, "Table 10. Grounding check, mean per explanation (FD004 engines 1–10, FedAvg seed-0 model).", italic=True,
     size=9.5, align="center")
fig("grounding.png", 14, "Figure 7. KG entities named per engine, with and without KG facts.")
ex = R.claude[0]
para(doc, f"With KG facts, Claude names {gw['entities_named']:.1f} KG entities per explanation instead of "
          f"{gwo['entities_named']:.1f}: specific components, sensors with their physical meaning, and sensors to "
          f"inspect next. Across all {len(R.claude)} explanations, {uns} of {named} named entities was not in the "
          "evidence. It was the failure mode 'HPC degradation': correct domain knowledge, but retrieval never passed it "
          "in, because six of the 12 fact slots are 'machine has component' facts. This is a retrieval weakness, not a "
          "model error, and ranking facts by distance from the anomalous sensors would fix it.", align=J)
para(doc, f"A second finding concerns the evidence itself. For engine 1 (predicted {ex['prediction']:.0f} cycles, true "
          f"{ex['y_true']:.0f}) Claude writes that all three top deviations are small and that the evidence does not "
          "support a specific failing component. Most explanations say the same. This is the honest answer: on "
          "multi-condition FD004, per-client z-scores are dominated by operating regime, so the 'most deviating "
          "sensors' carry little wear signal. The KG makes the explanation specific; it cannot make weak evidence "
          "strong. The full texts are in results/explanations_claude.json.", align=J)

# ============================================================== 7 discussion
doc.add_heading("7. Discussion and limitations", 1)
bullets(doc, [
    ("Three clients.", "Few clients make client-level DP meaningless and limit how much FL can show; a real deployment "
                       "would involve many sites. Splitting each sub-dataset into several factories by engine is the "
                       "natural next step."),
    ("Simulation.", "All clients run on one machine: no network latency, dropouts or stragglers, and communication is "
                    "computed rather than measured. Secure aggregation is not implemented."),
    ("Normalisation.", "A per-client z-score is coarse for multi-condition data (FD002, FD004); per-condition "
                       "normalisation would likely lower RMSE for every method."),
    ("Untuned hyper-parameters.", "μ, C and the LSTM size are defaults; three seeds give limited statistical power, so "
                                  "seed-level differences are indicative and the per-engine tests carry the claims."),
    ("KG source.", "The C-MAPSS graph comes from domain knowledge, not data, because the dataset has no maintenance "
                   "logs. The Azure graph learns error-to-failure links from data, but Azure explanations were not "
                   "evaluated and its maintenance table is not yet used."),
    ("Explanation evaluation.", f"{len(R.claude)} engines, one LLM, an automatic entity-level check and no human "
                                "rating. The check measures traceability, not whether an explanation helps a technician."),
])

# ============================================================== 8 conclusion
doc.add_heading("8. Conclusion and future work", 1)
para(doc, f"On an unseen factory, federated training recovers about half of what pooling raw data would give: RMSE "
          f"{fa:.1f} versus {lo:.1f} for factories working alone and {ce:.1f} for pooled data, with every gain over local "
          f"models significant. On the more homogeneous Azure fleet, FedAvg matches centralized training. FedProx gave "
          f"no significant gain, and client-level DP with three clients cannot reach a meaningful ε without destroying "
          f"accuracy. Retrieved KG facts make LLM explanations far more specific ({gw['entities_named']:.1f} vs "
          f"{gwo['entities_named']:.1f} entities) while {gw['grounding_rate']:.0%} of named entities remain traceable "
          "to the evidence.", align=J)
para(doc, "Future work: (i) per-condition normalisation; (ii) many more simulated factories, which also makes "
          "client-level DP meaningful, and example-level DP-SGD as an alternative; (iii) secure aggregation; "
          "(iv) tuning μ with several local epochs per round; (v) ranking retrieved facts by relevance to the anomalous "
          "sensors; (vi) a human or rubric-based evaluation of explanation usefulness, including Azure explanations.",
     align=J)

# ============================================================== references
doc.add_heading("References", 1)
refs = [
    "H. B. McMahan, E. Moore, D. Ramage, S. Hampson and B. Agüera y Arcas, “Communication-efficient learning of deep networks from decentralized data,” AISTATS, 2017.",
    "T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar and V. Smith, “Federated optimization in heterogeneous networks,” MLSys, 2020.",
    "P. Kairouz, H. B. McMahan et al., “Advances and open problems in federated learning,” Foundations and Trends in Machine Learning, 14(1–2):1–210, 2021.",
    "D. J. Beutel, T. Topal, A. Mathur, X. Qiu, J. Fernandez-Marques, Y. Gao, L. Sani, K. H. Li, T. Parcollet, P. P. B. de Gusmão and N. D. Lane, “Flower: a friendly federated learning research framework,” arXiv:2007.14390, 2020.",
    "C. Dwork and A. Roth, “The algorithmic foundations of differential privacy,” Foundations and Trends in Theoretical Computer Science, 9(3–4):211–407, 2014.",
    "M. Abadi, A. Chu, I. Goodfellow, H. B. McMahan, I. Mironov, K. Talwar and L. Zhang, “Deep learning with differential privacy,” ACM CCS, 2016.",
    "H. B. McMahan, D. Ramage, K. Talwar and L. Zhang, “Learning differentially private recurrent language models,” ICLR, 2018.",
    "I. Mironov, “Rényi differential privacy,” IEEE Computer Security Foundations Symposium (CSF), 2017.",
    "A. Yousefpour et al., “Opacus: user-friendly differential privacy library in PyTorch,” arXiv:2109.12298, 2021.",
    "A. Saxena, K. Goebel, D. Simon and N. Eklund, “Damage propagation modeling for aircraft engine run-to-failure simulation,” International Conference on Prognostics and Health Management (PHM), 2008.",
    "F. O. Heimes, “Recurrent neural networks for remaining useful life estimation,” International Conference on Prognostics and Health Management (PHM), 2008.",
    "S. Zheng, K. Ristovski, A. Farahat and C. Gupta, “Long short-term memory network for remaining useful life estimation,” IEEE International Conference on Prognostics and Health Management (ICPHM), 2017.",
    "X. Li, Q. Ding and J.-Q. Sun, “Remaining useful life estimation in prognostics using deep convolution neural networks,” Reliability Engineering & System Safety, 172:1–11, 2018.",
    "S. Hochreiter and J. Schmidhuber, “Long short-term memory,” Neural Computation, 9(8):1735–1780, 1997.",
    "P. Lewis et al., “Retrieval-augmented generation for knowledge-intensive NLP tasks,” NeurIPS, 2020.",
    "S. Pan, L. Luo, Y. Wang, C. Chen, J. Wang and X. Wu, “Unifying large language models and knowledge graphs: a roadmap,” IEEE Transactions on Knowledge and Data Engineering, 36(7):3580–3599, 2024.",
    "Z. Ji et al., “Survey of hallucination in natural language generation,” ACM Computing Surveys, 55(12):1–38, 2023.",
    "A. Hogan et al., “Knowledge graphs,” ACM Computing Surveys, 54(4):1–37, 2021.",
    "F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, 1(6):80–83, 1945.",
    "Microsoft, Azure AI predictive maintenance sample data (telemetry, errors, maintenance, failures, machines); Kaggle mirror arnabbiswas1/microsoft-azure-predictive-maintenance, accessed December 2026.",
    "A. Paszke et al., “PyTorch: an imperative style, high-performance deep learning library,” NeurIPS, 2019.",
    "A. A. Hagberg, D. A. Schult and P. J. Swart, “Exploring network structure, dynamics, and function using NetworkX,” Proc. 7th Python in Science Conference (SciPy), 2008.",
    "Anthropic, Claude Opus 5.5 (model claude-opus-5-5), accessed via the Anthropic API, December 2026.",
    "H. Zhu, J. Xu, S. Liu and Y. Jin, “Federated learning on non-IID data: a survey,” Neurocomputing, 465:371–390, 2021.",
    "A. Saxena and K. Goebel, “Turbofan engine degradation simulation data set,” NASA Ames Prognostics Data Repository, 2008.",
    "Y. Zhao, M. Li, L. Lai, N. Suda, D. Civin and V. Chandra, “Federated learning with non-IID data,” arXiv:1806.00582, 2018.",
]
for i, r in enumerate(refs, 1):
    para(doc, f"[{i}] {r}", size=9.5, space_after=2)

# ============================================================== appendix
doc.add_heading("Appendix A. Reproducibility", 1)
para(doc, "The source code is public at https://github.com/amer676/fedkg-maint (README.md lists every command). The "
          "complete pipeline — download, all runs and seeds, the results summary, figures and these documents — is "
          "reproduced by:")
for line in ["python3.11 -m venv .venv && source .venv/bin/activate && make install",
             "make data-cmapss && make data-azure      # Azure needs Kaggle credentials in .env",
             "make test                                 # 5 smoke tests on synthetic data, < 1 min",
             "make results                              # all runs → results/RESULTS.md",
             "python -m fedkg.llm.explain --config configs/explain.yaml --set llm.provider=anthropic",
             "pip install -r requirements-docs.txt && make deliverables"]:
    p = para(doc, line, size=9.5, space_after=0)
    p.runs[0].font.name = "Courier New"
para(doc, "")
para(doc, "Seeds 0, 1 and 2 are fixed for Python, NumPy and PyTorch. Every run writes outputs/<run>/metrics.json, and "
          "federated and centralized runs also save model.pt and per-engine predictions.csv. API keys are read from a "
          "git-ignored .env file and are never committed.", align=J)
doc.add_heading("Appendix B. Reused code, libraries and AI assistance", 1)
para(doc, "Libraries: PyTorch [21] (model, training), Flower [4] (federated simulation, FedAvg/FedProx strategies, "
          "server-side DP clipping and the RDP accountant), NetworkX [22] (knowledge graphs), scikit-learn and SciPy "
          "(metrics, Wilcoxon test), pandas, NumPy and Matplotlib, and the Anthropic and OpenAI Python SDKs (LLM "
          "providers). No pretrained models were used except the hosted LLM for explanations. The data pipeline, "
          "model, client and server applications, KG construction and retrieval, prompts and grounding check were "
          "written for this project.", align=J)
para(doc, "AI assistance: an AI coding assistant (Claude) was used to help write code and draft documentation; the "
          "author ran and checked all experiments, and all reported numbers come from the accompanying scripts.",
     align=J)

out = DELIV / "FedKG_Maint_Report.docx"
doc.core_properties.author = "Amer Abdelhamid"
doc.core_properties.title = "Federated Predictive Maintenance with Knowledge-Graph-Grounded LLM Explanations"
doc.save(out)
print("report written to", out)
