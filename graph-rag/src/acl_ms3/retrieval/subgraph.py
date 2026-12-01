"""Turn graph_cypher results into the nodes / edges / statements shown by the UI."""

_CAPTIONS = {
    "Driver": lambda p: f"{p.get('forename', '')} {p.get('surname', '')}".strip(),
    "Constructor": lambda p: p.get("constructor_name", ""),
    "Circuit": lambda p: p.get("circuit_name", ""),
    "Race": lambda p: f"{p.get('year', '')} {p.get('name', '')}".strip(),
    "Result": lambda p: f"Result P{p.get('positionOrder', '?')}",
    "PitStop": lambda p: f"Stop {p.get('stop', '?')}, lap {p.get('lap', '?')}",
}


def _plain(value):
    """Neo4j dates are not JSON types."""
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def build(records) -> dict | None:
    """records: raw driver records, each with `nodes` and `rels` lists."""
    nodes, edges = {}, {}
    for record in records:
        for node in record["nodes"]:
            label = next(iter(node.labels))
            props = {k: _plain(v) for k, v in node.items()}
            nodes[node.element_id] = {"label": label, "properties": props,
                                      "caption": _CAPTIONS.get(label, lambda p: label)(props)}
        for rel in record["rels"]:
            edges[rel.element_id] = (rel.start_node.element_id, rel.end_node.element_id, rel.type)
    if not nodes:
        return None
    short = {element_id: f"n{i}" for i, element_id in enumerate(nodes)}
    out_edges = [{"source": short[s], "target": short[t], "type": kind}
                 for s, t, kind in edges.values()]
    statements = sorted({f"({nodes[s]['label']})-[:{kind}]->({nodes[t]['label']})"
                         for s, t, kind in edges.values()})
    return {"nodes": [{"id": short[i], **n} for i, n in nodes.items()],
            "edges": out_edges, "statements": statements}
