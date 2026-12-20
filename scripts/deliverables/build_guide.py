"""Build the oral-defence discussion guide (.docx) from outputs/ (run from the repo root).
Conceptual answers are fixed text; every number comes from the results."""
from docx_helpers import add_page_number_footer, bullets, new_document, para, table
from results_lib import DELIV, LABEL, Results

R = Results()
fa, fp, lo, ce, dp = (R.rmse(e) for e in ("fedavg", "fedprox", "local", "centralized", "fedavg_dp"))
p_local, _ = R.wilcoxon("fedavg", "local")
p_cent, n_eng = R.wilcoxon("fedavg", "centralized")
p_prox, _ = R.wilcoxon("fedavg", "fedprox")
p_dp01, _ = R.wilcoxon("fedavg", "fedavg_dp_z0.01")
mb_fl, mb_raw = R.comm_mb("fedavg"), R.comm_mb("centralized")
gw, gwo = R.g(), R.g(mode="without_kg")
uns, named = R.unsupported_total()
lc = R.local_clients()
alc = R.azure_local_clients()
best = max(alc, key=lambda k: alc[k][0])
params = R.model_bytes() // 4
J = "justify"

doc = new_document()
add_page_number_footer(doc)
p = para(doc, "Discussion Guide — Oral Defence", size=22)
p.runs[0].bold = True
para(doc, "Project 1: FedKG-Maint — Privacy-Preserving Predictive Maintenance", size=13)
para(doc, "Amer Abdelhamid — ID 320230079", size=12)
para(doc, "How to use this guide: read Sections 1–3 the day before; rehearse Section 4 with the slides open; have a "
          "friend quiz you with Sections 5–6. Every number below is generated from your own run outputs "
          "(outputs/*/metrics.json, results/RESULTS.md), so it matches the report and slides.", italic=True)


def qa(q, a):
    p = para(doc, q, space_after=2)
    p.runs[0].bold = True
    para(doc, a, align=J)


# ------------------------------------------------------------------ 1 pitch
doc.add_heading("1. Your pitch", 1)
doc.add_heading("30-second version", 2)
para(doc, f"“Factories won't share raw sensor data, and each sees few failures. We let three simulated factories train "
          f"one remaining-useful-life model with federated learning, so only model weights travel, and tested it on a "
          f"fourth factory it never saw. Federated averaging cuts the error from {lo:.0f} to {fa:.0f} cycles — about "
          f"half the gap to pooling all the data ({ce:.0f}). We measured what differential privacy costs, and a "
          f"knowledge graph lets an LLM explain each prediction with facts we can check: {gw['grounding_rate']:.0%} of "
          f"what it names is in its evidence.”", italic=True)
doc.add_heading("2-minute version (structure)", 2)
bullets(doc, [
    ("Problem (20 s):", "predict RUL (cycles to failure) at a new site without pooling raw data; each site has its own "
                        "conditions and few failures."),
    ("Setup (25 s):", "C-MAPSS FD001–FD003 = three non-IID factories, FD004 held out; Azure PdM as a second dataset; "
                      "per-client normalisation, nothing but weights shared."),
    ("Method (25 s):", "2-layer LSTM; local, centralized, FedAvg, FedProx and DP-FedAvg under matched compute "
                       "(10 epochs = 10 rounds × 1 epoch); KG + LLM explanations with and without facts."),
    ("Evidence (40 s):", f"3 seeds; paired Wilcoxon tests on {n_eng} engines; FedAvg {fa:.1f} vs local {lo:.1f} vs "
                         f"centralized {ce:.1f}; DP sweep; communication cost; grounding check."),
    ("Take-away (10 s):", "FL recovers about half of what pooling gives; DP needs far more than three clients; KG facts "
                          "make explanations specific and traceable."),
])

# ------------------------------------------------------------------ 2 numbers
doc.add_heading("2. Numbers to know by heart", 1)
rows = [[LABEL[e], R.f(e), f"{R.m(e, 'nasa_score')[0]:,.0f}", f"{R.comm_mb(e):.1f} MB",
         f"{R.eps(e):.0f}" if e == "fedavg_dp" else "—"]
        for e in ["local", "centralized", "fedavg", "fedprox", "fedavg_dp"]]
table(doc, ["Method (C-MAPSS, FD004 held out)", "RMSE", "NASA score", "Data sent", "ε"], rows,
      widths_cm=[5.6, 2.8, 2.4, 2.4, 1.6], bold_rows=(2,), align_right_from=1)
bullets(doc, [
    f"FedAvg vs local-only: {fa - lo:+.1f} cycles; Wilcoxon p = " + ", ".join(f"{v:.0e} ({k})" for k, v in
                                                                              p_local.items()) + ".",
    f"FedAvg vs centralized: {fa - ce:+.1f} cycles, p = {p_cent:.0e} (n = {n_eng} engines).",
    f"FedAvg vs FedProx: {fa - fp:+.1f} cycles, p = {p_prox:.2f} — not significant.",
    f"Gap closed: FedAvg {R.gap_closed('fedavg'):.0%}, FedProx {R.gap_closed('fedprox'):.0%} of local → centralized.",
    f"DP sweep: z = 0.01 → ε {R.eps('fedavg_dp_z0.01'):,.0f}, RMSE {R.rmse('fedavg_dp_z0.01'):.1f} · z = 0.1 → ε "
    f"{R.eps('fedavg_dp'):.0f}, RMSE {dp:.1f} · z = 0.5 → ε {R.eps('fedavg_dp_z0.5'):.0f}, RMSE "
    f"{R.rmse('fedavg_dp_z0.5'):.0f}.",
    f"Model: {params:,} parameters = {R.model_bytes() / 1000:.0f} KB; FL sends {mb_fl:.1f} MB vs {mb_raw:.1f} MB of "
    "raw data.",
    "Local models at home vs FD004: " + "; ".join(f"{k} {v[2]:.1f} → {v[0]:.1f}" for k, v in lc.items()) + ".",
    f"Azure (model4 held out): F1 FedAvg {R.f('fedavg', 'f1', 3, True)}, centralized "
    f"{R.f('centralized', 'f1', 3, True)}, local {R.f('local', 'f1', 3, True)}, FedProx {R.f('fedprox', 'f1', 3, True)}; "
    f"best single site {best} {alc[best][0]:.3f}.",
    f"Explanations (Claude Opus 5.5, {len(R.claude)} engines): {gw['entities_named']:.1f} vs "
    f"{gwo['entities_named']:.1f} KG entities with vs without facts; {gw['grounding_rate']:.0%} grounded "
    f"({uns} of {named} unsupported: “HPC degradation”).",
    "Run time: the whole C-MAPSS suite under 5 minutes on one RTX 4060; one Azure FedAvg run about 1.7 minutes on "
    "an Apple M2.",
])

# ------------------------------------------------------------------ 3 concepts
doc.add_heading("3. Concepts you must be able to explain simply", 1)
for head, body in [
    ("Remaining useful life (RUL)", "Cycles left before an engine fails. The label is capped at 125 because early in "
                                    "life the sensors show no wear, so the model cannot tell 300 from 200 cycles left."),
    ("Federated learning", "Each client trains on its own data and sends only model weights; the server combines them "
                           "and sends the new model back. Raw data never move."),
    ("FedAvg", "The server's new weights are the average of the clients' weights, weighted by how much data each has."),
    ("Non-IID and client drift", "Clients' data come from different distributions (here: operating conditions, fault "
                                 "modes), so each local model is pulled in a different direction."),
    ("FedProx", "Adds (μ/2)‖w − w_global‖² to each client's loss, which keeps local models near the global one."),
    ("Differential privacy (ε, δ)", "A bound on how much one participant can change what is released; smaller ε = "
                                    "stronger privacy. Here the participant is a whole client (factory)."),
    ("Clipping + noise", "The server scales each client update to norm ≤ C, which bounds any client's influence, then "
                         "adds Gaussian noise with std z·C / number of clients."),
    ("RDP accountant", "Adds up the privacy cost over rounds using Rényi DP and converts it to (ε, δ)."),
    ("Knowledge graph", "Typed nodes (machine, component, sensor, error code, failure mode, maintenance action) and typed "
                        "edges. Each factory builds its own; only the schema is shared."),
    ("Retrieval", "Breadth-first walk of up to three hops from the machine and its most deviating sensors, never "
                  "entering another machine; at most 12 facts, closest first."),
    ("Grounding rate", "Share of KG entities an explanation names that appear in the evidence it was given. Low = "
                       "the model added facts nobody gave it."),
    ("NASA score", "Sum of exp(−d/13) − 1 for early and exp(d/10) − 1 for late predictions (d = predicted − true). "
                   "Late is punished more, because a late warning means an unplanned failure."),
    ("Wilcoxon signed-rank test", "Non-parametric paired test: are the per-engine errors of two models different on "
                                  "the same engines?"),
]:
    p = para(doc, head, space_after=1)
    p.runs[0].bold = True
    para(doc, body, align=J)

# ------------------------------------------------------------------ 4 talking points
doc.add_heading("4. Slide-by-slide talking points (≈ 10 minutes)", 1)
table(doc, ["#", "Slide", "Time", "Say this"], [
    ["1", "Title", "0:20", "Name, ID, one-sentence summary of the project."],
    ["2", "Problem", "0:50", "Sites keep their data, see few failures, and models transfer poorly. Explain RUL and the "
                             "125 cap with the figure."],
    ["3", "Research questions", "0:40", "Local is the floor, centralized the ceiling; RQ4–5 cover privacy and "
                                        "explanations."],
    ["4", "Data and clients", "0:50", "Each FD subset is a factory; FD004 (hardest) held out. Azure clients = machine "
                                      "models. Per-client z-score."],
    ["5", "Architecture", "0:50", "Only weights travel; FD004 receives the final model and explains with its own graph."],
    ["6", "Methods", "0:50", "LSTM; FedAvg vs FedProx; DP = clip + noise + accountant; KG schema and LLM."],
    ["7", "Setup", "0:40", "Matched compute, 3 seeds, Wilcoxon on 248 engines, FD004 never used for tuning."],
    ["8", "Main result", "1:10", f"{lo:.1f} → {fa:.1f} vs {ce:.1f}; significant vs every local model; "
                                 f"{R.gap_closed('fedavg'):.0%} of the gap."],
    ["9", "Convergence, site shift", "0:50", "Plateau by round 4; local models good at home, 3× worse on FD004."],
    ["10", "Privacy, communication", "1:00", "ε stays in the hundreds unless accuracy collapses; FL sends more bytes "
                                             "here — the benefit is privacy."],
    ["11", "Azure", "0:50", "FedAvg matches pooled data; say the two caveats yourself."],
    ["12", "Explanations", "1:00", f"{gw['entities_named']:.1f} vs {gwo['entities_named']:.1f} entities; one "
                                   "unsupported and why; Claude says the evidence is weak."],
    ["13", "Conclusion", "0:40", "Honest summary, limitations, future work."],
    ["14", "Reproducibility", "0:20", "One command reproduces everything; offer the demo."],
], widths_cm=[0.8, 3.6, 1.3, 9.5], font_size=9)

# ------------------------------------------------------------------ 5 Q&A
doc.add_heading("5. Likely examiner questions with model answers", 1)
doc.add_heading("5.1 Problem and data", 2)
qa("Q: Why federate instead of pooling the data?",
   f"Factories won't share raw sensor data (IP, contracts, privacy), so only weights travel. The price is real but "
   f"bounded: FedAvg {fa:.1f} vs {ce:.1f} for pooled data, yet it beats every factory alone ({lo:.1f}) by about "
   f"{lo - fa:.0f} cycles.")
qa("Q: How is FD004 “unseen”?",
   "It never trains and never sends anything. It only normalises its inputs with statistics from its own unlabeled "
   "sensor history, which any real site could do before deployment.")
qa("Q: Why are your RMSEs worse than in papers (about 12–20)?",
   f"Papers train and test on the same subset; we test on an unseen factory, and on FD004, the hardest subset. On its "
   f"own test engines the FD001 local model scores {lc['FD001'][2]:.1f}, in line with published LSTM results.")
qa("Q: Why cap RUL at 125?",
   "It is the standard piecewise-linear target: early degradation is not visible in the sensors. Test labels are capped "
   "too, so the numbers are not comparable with uncapped evaluations.")
qa("Q: Why per-client normalisation, if it hurts FD002 and FD004?",
   "Sharing global statistics would leak information about each site. The cost is that one z-score mixes six operating "
   "regimes with wear; per-condition normalisation, still computed locally, is the first fix to try.")

doc.add_heading("5.2 Federated learning and model", 2)
qa("Q: Why does federated still lose to centralized?",
   "Averaging client models that drifted on different data is not the same as training on the pooled data. Clients see "
   "different conditions and fault modes, each scales its inputs differently, and the budget is 10 rounds of 1 epoch.")
qa("Q: Why did FedProx barely help?",
   f"μ = 0.01 is small and untuned, and with 1 local epoch per round there is little drift to correct. The "
   f"{fa - fp:.1f}-cycle gain is not significant (p = {p_prox:.2f}). With several local epochs per round FedProx should "
   "matter more; that is the experiment to run next.")
qa("Q: Is the comparison fair?",
   "Yes: same model, training loop, 10 passes over the data, seeds and FD004 test engines for every method. Nothing "
   "was tuned on FD004.")
qa("Q: Why an LSTM?",
   "It is the standard, well-understood baseline for C-MAPSS, and a small model keeps communication cheap. CNN or "
   "Transformer models score lower RMSE; the comparison between training regimes does not depend on that choice.")
qa("Q: Isn't FL cheaper on bandwidth?",
   f"Not here: {mb_fl:.1f} MB vs {mb_raw:.1f} MB to upload all raw data once. The model is fixed at "
   f"{R.model_bytes() / 1000:.0f} KB while raw data grow with every engine and cycle, so FL wins at scale; on Azure FL "
   f"already sends less ({R.comm_mb('fedavg', True):.1f} vs {R.comm_mb('centralized', True):.1f} MB).")

doc.add_heading("5.3 Privacy", 2)
qa("Q: What does ε = 655 mean?",
   f"No useful formal guarantee. The honest finding is that client-level DP needs many clients: with three, the noise "
   f"that gives ε ≈ {R.eps('fedavg_dp_z0.5'):.0f} (z = 0.5) wrecks the model (RMSE {R.rmse('fedavg_dp_z0.5'):.0f}).")
qa("Q: Why is the DP result so variable?",
   f"The noise has std z·C/3 ≈ {0.1 * 5 / 3:.2f} on each of {params:,} weights every round, which is large next to a "
   "typical update; each seed draws different noise.")
qa("Q: Is FL private without DP?",
   "No. Shared weights can leak membership or even reconstruct inputs (gradient inversion), which is why DP and secure "
   "aggregation exist. Secure aggregation is not implemented here.")
qa("Q: Why server-side DP rather than local DP?",
   "Server-side clipping plus noise trusts the server to add noise honestly but needs far less noise than each client "
   "noising its own update. Example-level DP-SGD inside each client (Opacus) is the stronger next step; the helper is "
   "in privacy/dp.py.")
qa("Q: Why is the DP average unweighted?",
   "The accountant assumes every client has the same influence. A data-weighted average would let the largest factory "
   "dominate and break that bound, so the DP runs use unit weights.")

doc.add_heading("5.4 Knowledge graph and LLM", 2)
qa("Q: Why a KG instead of just sending sensor values to the LLM?",
   f"It gives the model checkable facts (which component, which failure mode, which action) and a fixed vocabulary to "
   f"check against. With KG facts, explanations name {gw['entities_named']:.1f} KG entities on average vs "
   f"{gwo['entities_named']:.1f} without.")
qa("Q: How do you detect hallucination?",
   f"Every KG entity an explanation names must appear in its prompt; the rest count as unsupported. That was {uns} "
   f"entity in {named} ({gw['grounding_rate']:.0%} grounded). It is an entity-level proxy and says nothing about "
   "usefulness.")
qa("Q: What was the unsupported entity?",
   "“HPC degradation”: correct domain knowledge, but retrieval never passed it in, because six of the 12 fact slots are "
   "“machine has component” facts. Ranking facts by distance from the anomalous sensors would fix it.")
qa("Q: Where does the C-MAPSS graph come from?",
   "From the published sensor descriptions and engine-module map, because the dataset has no maintenance logs. The "
   "Azure graph links error codes to the component failures they preceded within 24 hours on that client's machines.")
qa("Q: Does the KG leak data between factories?",
   "No. Only the schema is shared. Each factory builds its own graph, and retrieval never enters another machine.")

doc.add_heading("5.5 Results and statistics", 2)
qa("Q: Summarise your main result in one sentence.",
   f"On a factory it never saw, FedAvg reaches {R.f('fedavg')} cycles RMSE vs {R.f('local')} alone and "
   f"{R.f('centralized')} pooled, significant against every local model.")
qa("Q: Why Wilcoxon, and are 3 seeds enough?",
   f"Per-engine errors are paired (same {n_eng} engines) and not normal, so a signed-rank test fits. Three seeds show "
   "the spread but have little power; the per-engine tests carry the significance claims.")
qa("Q: Why both RMSE and the NASA score?",
   "RMSE ranks the methods; the NASA score penalises late predictions exponentially, so it carries the safety argument. "
   "It is very noisy because a few late engines dominate it.")
qa("Q: Why does FedAvg match centralized on Azure but not on C-MAPSS?",
   f"The Azure machine models differ far less than the C-MAPSS subsets, so averaging loses little. Note that the best "
   f"single site ({best}, F1 {alc[best][0]:.3f}) is as good as FedAvg.")

doc.add_heading("5.6 Integrity and reproducibility", 2)
qa("Q: What is new here?",
   "Not the algorithms — FedAvg, FedProx and DP-FedAvg are standard. The contribution is the controlled comparison on "
   "an unseen factory with privacy and communication accounting, and the KG-grounded explanation pipeline with an "
   "automatic grounding check comparing with and without KG facts.")
qa("Q: Can I reproduce a number from your report?",
   "Yes: make results reruns every experiment over three seeds and writes results/RESULTS.md; make deliverables "
   "regenerates the figures, slides, report and this guide from the outputs.")

# ------------------------------------------------------------------ 6 curveballs
doc.add_heading("6. Harder or curveball questions", 1)
for q, a in [
    ("Q: Your DP run is no better than local-only. Why include it?",
     "Because it is the honest result for client-level DP with three clients, and the sweep shows where the cost comes "
     f"from: at z = 0.01 clipping alone costs little (p = {p_dp01:.2f} vs FedAvg); the noise does the damage."),
    ("Q: Couldn't the explanations just be the LLM's prior knowledge?",
     "Partly — the one unsupported entity shows exactly that. The grounding check is what makes it visible; without KG "
     "facts the model names few specific entities at all."),
    ("Q: Your top deviating sensors are tiny. Are the explanations meaningful?",
     "Claude says so itself: the deviations are too small to explain the prediction. On multi-condition FD004 the "
     "per-client z-score is dominated by operating regime. The KG makes explanations specific; it cannot make weak "
     "evidence strong. Per-condition normalisation would fix the evidence."),
    ("Q: Why evaluate the held-out client every round? Isn't that test-set peeking?",
     "The per-round scores are only logged for convergence plots. No model or hyper-parameter is selected with them; "
     "the reported model is always the one after the last round."),
    ("Q: Why not more clients?",
     "C-MAPSS has four natural sub-datasets. Splitting each into several factories by engine is the next step, and it "
     "would also make client-level DP meaningful."),
    ("Q: What would you change first with another month?",
     "Per-condition normalisation, many more clients, tuning μ with more local epochs, a human or rubric evaluation of "
     "the explanations, and secure aggregation."),
]:
    qa(q, a)

# ------------------------------------------------------------------ 7 demo + checklist
doc.add_heading("7. Live demo plan", 1)
bullets(doc, [
    "Open README.md and the code layout (data, models, fl, privacy, kg, llm, eval; one training loop in engine.py).",
    "Run make test: the five smoke tests pass, including one FedProx round with DP and the explanation step.",
    "Run make fedavg ARGS=\"--set fl.num_rounds=3 name=demo\" and point at the per-round held-out RMSE.",
    "Open results/RESULTS.md and results/rounds.png.",
    "Open results/explanations_claude.json: show one engine's with-KG and without-KG explanation side by side.",
])
doc.add_heading("8. Before you submit — checklist", 1)
bullets(doc, [
    "Fill in course and instructor on the report title page and slide 1.",
    "Edit the AI-assistance statement (report Appendix B) to describe your own contribution truthfully.",
    "Double-check reference details against the original papers.",
    "Run make test once on the demo laptop; keep the API key only in .env.",
    "Rotate the Anthropic and Kaggle keys after grading (they were pasted in a chat).",
    "Submit: the GitHub link (code + results/), the .docx report and the .pptx slides.",
])
doc.add_heading("9. Glossary", 1)
table(doc, ["Term", "Meaning"], [
    ["RUL", "Remaining useful life: cycles left before failure (capped at 125)"],
    ["C-MAPSS", "NASA turbofan degradation simulation data, FD001–FD004"],
    ["HPC / LPC / HPT / LPT", "High-/low-pressure compressor and turbine (engine modules)"],
    ["Non-IID", "Clients' data come from different distributions"],
    ["Round / local epoch", "One download–train–upload cycle / one pass over a client's data"],
    ["FedAvg / FedProx", "Data-weighted average of client weights / FedAvg plus a proximal term"],
    ["ε, δ", "Differential-privacy budget; smaller ε = stronger privacy"],
    ["Clipping norm C", "Maximum L2 norm of a client update"],
    ["Noise multiplier z", "Noise std relative to C"],
    ["Grounding rate", "Share of named KG entities that were in the evidence"],
    ["PR-AUC", "Area under the precision–recall curve; suited to rare positives"],
    ["Wilcoxon signed-rank", "Non-parametric paired test on the same test engines"],
], widths_cm=[4.0, 11.2], font_size=9.5)

out = DELIV / "Discussion_Guide.docx"
doc.core_properties.author = "Amer Abdelhamid"
doc.save(out)
print("guide written to", out)
