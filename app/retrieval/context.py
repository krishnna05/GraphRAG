"""Bound the evidence block independently of the generation backend."""


def build_context(rows: list[dict], max_bytes: int = 6400, limit: int = 8):
    lines, references, seen = [], {}, set()
    remaining = max_bytes
    for row in rows:
        if len(lines) == limit:
            break
        evidence = row["chunk"] if "offset" in row else f"{row['name']} - {row['summary']}"
        key = evidence.strip()
        if not key or key in seen:
            continue
        label = f"[{len(lines) + 1}]"
        line = f"{label} {evidence}"
        if row.get("path"):
            line += "\nGraph path: " + " | ".join(row["path"])
        cost = len(line.encode("utf-8")) + int(bool(lines))
        if cost > remaining:
            continue
        remaining -= cost
        lines.append(line)
        references[label] = row
        seen.add(key)
    return "\n".join(lines), references
