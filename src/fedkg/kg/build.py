"""Build one client's local maintenance graph (no data leaves the client).

C-MAPSS has no maintenance logs, so its graph comes from published domain knowledge
(sensor -> engine module, fault modes per sub-dataset). Azure's graph is built from the
client's own error/failure/maintenance tables.
"""

import networkx as nx
import pandas as pd

from fedkg.kg.schema import add_edge, add_node, node_id

# C-MAPSS sensor -> (description, component), after Saxena et al. (2008)
CMAPSS_SENSORS = {
    "s_1": ("fan inlet temperature T2", "fan"), "s_2": ("LPC outlet temperature T24", "LPC"),
    "s_3": ("HPC outlet temperature T30", "HPC"), "s_4": ("LPT outlet temperature T50", "LPT"),
    "s_5": ("fan inlet pressure P2", "fan"), "s_6": ("bypass-duct pressure P15", "fan"),
    "s_7": ("HPC outlet pressure P30", "HPC"), "s_8": ("physical fan speed Nf", "fan"),
    "s_9": ("physical core speed Nc", "HPC"), "s_10": ("engine pressure ratio epr", "LPT"),
    "s_11": ("HPC outlet static pressure Ps30", "HPC"), "s_12": ("fuel flow / Ps30 ratio phi", "combustor"),
    "s_13": ("corrected fan speed NRf", "fan"), "s_14": ("corrected core speed NRc", "HPC"),
    "s_15": ("bypass ratio BPR", "fan"), "s_16": ("burner fuel-air ratio farB", "combustor"),
    "s_17": ("bleed enthalpy htBleed", "HPC"), "s_18": ("demanded fan speed", "fan"),
    "s_19": ("demanded corrected fan speed", "fan"), "s_20": ("HPT coolant bleed W31", "HPT"),
    "s_21": ("LPT coolant bleed W32", "LPT"),
}
CMAPSS_FAULTS = {"FD001": ["HPC degradation"], "FD002": ["HPC degradation"],
                 "FD003": ["HPC degradation", "fan degradation"], "FD004": ["HPC degradation", "fan degradation"]}
FAULT_INFO = {  # failure mode -> (component, maintenance action)
    "HPC degradation": ("HPC", "HPC borescope inspection and compressor wash"),
    "fan degradation": ("fan", "fan blade inspection and replacement"),
}


def build_cmapss_graph(client: str, unit_ids) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph(client=client)
    components = {comp for _, comp in CMAPSS_SENSORS.values()}
    for comp in components:
        add_node(g, "component", comp)
    for s, (desc, comp) in CMAPSS_SENSORS.items():
        add_node(g, "sensor", s, description=desc)
        add_edge(g, node_id("component", comp), "monitored_by", node_id("sensor", s))
    for fm in CMAPSS_FAULTS[client]:
        comp, action = FAULT_INFO[fm]
        add_node(g, "failure_mode", fm)
        add_node(g, "maintenance_action", action)
        add_edge(g, node_id("failure_mode", fm), "affects", node_id("component", comp))
        add_edge(g, node_id("failure_mode", fm), "mitigated_by", node_id("maintenance_action", action))
        add_edge(g, node_id("maintenance_action", action), "targets", node_id("component", comp))
    for u in unit_ids:
        m = add_node(g, "machine", f"{client}-unit-{int(u)}")
        for comp in components:
            add_edge(g, m, "has_component", node_id("component", comp))
    return g


def build_azure_graph(tables: dict, model: str, lookback_hours: int = 24) -> nx.MultiDiGraph:
    """Error codes link to the failure modes they preceded (within `lookback_hours`) on this client's machines."""
    g = nx.MultiDiGraph(client=model)
    machines = tables["machines"][tables["machines"]["model"] == model]
    ids = set(machines["machineID"])
    for i in range(1, 5):
        comp = f"comp{i}"
        add_node(g, "component", comp)
        fm = add_node(g, "failure_mode", f"{comp} failure")
        act = add_node(g, "maintenance_action", f"replace {comp}")
        add_edge(g, fm, "affects", node_id("component", comp))
        add_edge(g, fm, "mitigated_by", act)
        add_edge(g, act, "targets", node_id("component", comp))
    for s in ("volt", "rotate", "pressure", "vibration"):
        add_node(g, "sensor", s)
    for _, row in machines.iterrows():
        m = add_node(g, "machine", str(row["machineID"]), model=model, age=int(row["age"]))
        for i in range(1, 5):
            add_edge(g, m, "has_component", node_id("component", f"comp{i}"))
        for s in ("volt", "rotate", "pressure", "vibration"):
            add_edge(g, m, "monitored_by", node_id("sensor", s))

    errors = tables["errors"][tables["errors"]["machineID"].isin(ids)]
    failures = tables["failures"][tables["failures"]["machineID"].isin(ids)]
    pairs = errors.merge(failures, on="machineID", suffixes=("_err", "_fail"))
    lag = pairs["datetime_fail"] - pairs["datetime_err"]
    pairs = pairs[(lag >= pd.Timedelta(0)) & (lag <= pd.Timedelta(hours=lookback_hours))]
    for (err, comp), n in pairs.groupby(["errorID", "failure"]).size().items():
        e = add_node(g, "error_code", err)
        add_edge(g, e, "signals", node_id("failure_mode", f"{comp} failure"), count=int(n))
    return g
