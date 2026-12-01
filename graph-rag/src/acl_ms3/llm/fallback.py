"""Direct reading of the retrieved rows, used when a model call fails."""


def describe(rows: list[dict], scope: str) -> str:
    lines = ["From the knowledge graph:"]
    for row in rows:
        fields = []
        for key, value in row.items():
            if value is None:
                value = ("not available in our dataset" if key == "Qualifying_Position"
                         else "not recorded")
            fields.append(f"{key.replace('_', ' ')}: {value}")
        lines.append("- " + "; ".join(fields))
    if scope:
        lines.append(f"Scope: {scope}")
    return "\n".join(lines)
