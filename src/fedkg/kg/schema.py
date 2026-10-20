"""Shared KG schema. Every client builds its own local graph with these node and edge types."""

import networkx as nx

NODE_TYPES = ("machine", "component", "sensor", "error_code", "failure_mode", "maintenance_action")

# relation -> (allowed source types, allowed target types)
EDGE_TYPES = {
    "has_component": ({"machine"}, {"component"}),
    "monitored_by": ({"machine", "component"}, {"sensor"}),
    "signals": ({"error_code"}, {"failure_mode"}),
    "affects": ({"failure_mode"}, {"component"}),
    "mitigated_by": ({"failure_mode"}, {"maintenance_action"}),
    "targets": ({"maintenance_action"}, {"component"}),
}


def node_id(ntype: str, name: str) -> str:
    return f"{ntype}:{name}"


def add_node(g: nx.MultiDiGraph, ntype: str, name: str, **attrs) -> str:
    assert ntype in NODE_TYPES, ntype
    nid = node_id(ntype, name)
    g.add_node(nid, type=ntype, name=name, **attrs)
    return nid


def add_edge(g: nx.MultiDiGraph, src: str, rel: str, dst: str, **attrs) -> None:
    srcs, dsts = EDGE_TYPES[rel]
    assert g.nodes[src]["type"] in srcs and g.nodes[dst]["type"] in dsts, (src, rel, dst)
    g.add_edge(src, dst, key=rel, rel=rel, **attrs)
