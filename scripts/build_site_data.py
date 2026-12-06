#!/usr/bin/env python3
"""Build the JSON files used by the project site (docs/).

Usage:  python scripts/build_site_data.py
Reads the benchmark, expert-annotation and result files of this repository
and writes docs/data/*.json. Run it again whenever those files change.
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
TASKS = [
    ("word_content", "Word Contents", "word_content.txt"),
    ("treedepth", "Tree Depth", "treedepth.txt"),
    ("bshift", "BShift", "bshift.txt"),
    ("somo", "SOMO", "somo.txt"),
    ("coordinv", "Coord_Inv", "coordinv.txt"),
]


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for key, name, fname in TASKS:
        rows = []
        with open(ROOT / "data" / "Probing Task Set" / fname, encoding="utf-8") as f:
            for line in f:
                split, label, sent = line.rstrip("\n").split("\t", 2)
                rows.append([split, label, sent])
        (OUT / f"task_{key}.json").write_text(
            json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        splits = Counter(r[0] for r in rows)
        labels = Counter(r[1] for r in rows)
        summary.append({
            "key": key, "name": name, "file": fname, "n": len(rows),
            "splits": {s: splits.get(s, 0) for s in ("tr", "va", "te")},
            "labels": dict(sorted(labels.items(), key=lambda kv: (len(kv[0]), kv[0]))),
        })
    ann = read_csv(ROOT / "data" / "expert_annotations" / "expert_annotations_250samples.csv")
    pairs = [{"id": int(r["sample_id"]), "a": r["original_text"], "b": r["modified_text"],
              "llm": float(r["score"])} for r in ann]
    res = ROOT / "results"
    site = {
        "tasks": summary,
        "table3": read_csv(res / "table3_main_comparison.csv"),
        "table4": read_csv(res / "table4_controlled_comparison.csv"),
        "mcnemar": read_csv(res / "tableA4_mcnemar.csv"),
        "validation": read_csv(res / "tableA5_human_validation.csv"),
        "topics": read_csv(res / "bertopic_topics_30.csv"),
        "pairs": pairs,
    }
    (OUT / "site.json").write_text(json.dumps(site, ensure_ascii=False, separators=(",", ":")),
                                   encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.glob("*.json")))


if __name__ == "__main__":
    main()
