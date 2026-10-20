"""Retrieve KG facts near a machine (and its most anomalous sensors) as short text lines."""

import networkx as nx

from fedkg.kg.schema import node_id


def _label(g: nx.MultiDiGraph, n: str) -> str:
    d = g.nodes[n]
    return f"{d['type']} '{d['name']}'" + (f" ({d['description']})" if "description" in d else "")


def retrieve_facts(g: nx.MultiDiGraph, machine: str, sensors: list[str] | None = None, max_hops: int = 3,
                   max_facts: int = 12) -> list[str]:
    """Breadth-first over the undirected graph from the machine (+ key sensors), never entering other machines.

    Facts come out closest-first, so the most specific ones survive the `max_facts` cut.
    """
    start = [node_id("machine", machine)] + [node_id("sensor", s) for s in sensors or []]
    start = [n for n in start if n in g]
    ug = g.to_undirected(as_view=True)
    depth = {n: 0 for n in start}
    frontier = list(start)
    for d in range(1, max_hops + 1):
        nxt = []
        for n in frontier:
            for nb in ug.neighbors(n):
                if nb not in depth and g.nodes[nb]["type"] != "machine":
                    depth[nb] = d
                    nxt.append(nb)
        frontier = nxt

    edges = [(max(depth[u], depth[v]), u, v, data) for u, v, data in g.edges(data=True) if u in depth and v in depth]
    edges.sort(key=lambda e: (e[0], e[1], e[2]))
    facts = []
    for _, u, v, data in edges:
        extra = f" [seen {data['count']}x]" if "count" in data else ""
        facts.append(f"{_label(g, u)} --{data['rel']}--> {_label(g, v)}{extra}")
    return facts[:max_facts]
