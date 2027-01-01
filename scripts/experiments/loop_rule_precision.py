"""Sample JL021/JL023 findings for hand labelling, then score the labels.

``sample`` draws a seeded random sample from a directory of ``jaxlint check --format json``
outputs. ``score`` reads two independent label files plus a file of rulings on their
disagreements. Labels and samples quote other projects, so keep them out of this repository.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
from pathlib import Path

LOG = logging.getLogger("loop_rule_precision")
RULES = ("JL021", "JL023")
LABELS = ("right", "wrong", "unclear")


def read_findings(directory: Path) -> list[dict]:
    """Every diagnostic in ``directory``; a file may hold several concatenated JSON arrays."""
    decoder = json.JSONDecoder()
    out: list[dict] = []
    for path in sorted(directory.glob("*.json")):
        text, at = path.read_text(), 0
        while at < len(text):
            if text[at].isspace():
                at += 1
                continue
            batch, at = decoder.raw_decode(text, at)
            out += batch
    return out


def sample(findings: list[dict], per_rule: int, seed: int) -> list[dict]:
    """A simple random sample of ``per_rule`` findings of each rule, with stable ids."""
    rng = random.Random(seed)
    items: list[dict] = []
    for rule in RULES:
        pool = sorted(
            (d for d in findings if d["rule_id"] == rule),
            key=lambda d: (d["path"], d["line"], d["col"]),
        )
        for i, d in enumerate(rng.sample(pool, min(per_rule, len(pool)))):
            items.append(
                {"id": f"{rule}-{i:02d}", "rule": rule, "population": len(pool)}
                | {k: d[k] for k in ("path", "line", "col", "message")}
            )
    return items


def wilson(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for ``right`` successes out of ``n``."""
    if n == 0:
        return (0.0, 1.0)
    p, z2 = right / n, z * z
    centre = p + z2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return ((centre - half) / (1 + z2 / n), (centre + half) / (1 + z2 / n))


def score(items: list[dict], first: dict, second: dict, rulings: dict) -> dict:
    """Precision per rule over the items labelled right or wrong after adjudication."""
    result: dict = {}
    agreed = 0
    counts = {rule: dict.fromkeys(LABELS, 0) for rule in RULES}
    for item in items:
        key = item["id"]
        a, b = first[key], second[key]
        if a == b:
            agreed += 1
        label = a if a == b else rulings[key]
        counts[item["rule"]][label] += 1
    for rule in RULES:
        c = counts[rule]
        n = c["right"] + c["wrong"]
        low, high = wilson(c["right"], n)
        name = rule.lower()
        result |= {f"{name}_{k}": v for k, v in c.items()}
        result[f"{name}_precision"] = c["right"] / n if n else 0.0
        result[f"{name}_low"], result[f"{name}_high"] = low, high
    result["min_precision"] = min(result[f"{r.lower()}_precision"] for r in RULES)
    result["agreement"] = agreed / len(items)
    result["n_items"] = len(items)
    return result


def self_test() -> None:
    """Positive and negative controls for the scorer."""
    items = [{"id": f"{r}-{i}", "rule": r} for r in RULES for i in range(4)]
    good = {i["id"]: "right" for i in items}
    bad = good | {f"JL023-{i}": "wrong" for i in range(3)}
    assert score(items, good, good, {})["min_precision"] == 1.0
    split = score(items, good, bad, {f"JL023-{i}": "wrong" for i in range(3)})
    assert split["min_precision"] == 0.25 and split["agreement"] == 0.625


def load_labels(path: Path) -> dict:
    """``{id: label}`` from JSON lines with ``id`` and ``label``."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    labels = {row["id"]: row["label"] for row in rows}
    unknown = set(labels.values()) - set(LABELS)
    if unknown:
        raise ValueError(f"{path}: unknown labels {sorted(unknown)}")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--findings", type=Path, required=True)
    s.add_argument("--per-rule", type=int, default=30)
    s.add_argument("--seed", type=int, default=270101)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("score")
    for name in ("items", "first", "second", "rulings", "out"):
        c.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    self_test()
    if args.command == "sample":
        items = sample(read_findings(args.findings), args.per_rule, args.seed)
        args.out.write_text("".join(json.dumps(i) + "\n" for i in items))
        LOG.info("sampled %d findings", len(items))
        return
    items = [json.loads(line) for line in args.items.read_text().splitlines()]
    result = score(
        items,
        load_labels(args.first),
        load_labels(args.second),
        load_labels(args.rulings),
    )
    text = json.dumps(result, indent=2)
    args.out.write_text(text)
    if os.environ.get("BTH_RESULTS_PATH"):
        Path(os.environ["BTH_RESULTS_PATH"]).write_text(text)
    LOG.info("%s", text)


if __name__ == "__main__":
    main()
