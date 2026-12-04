"""Build the corpus index: every cell of the main registrations joined to its run folder.

A cell is published (metrics.json), a refusal (the method refused the model and wrote
refusal.json), one of two classes of cells without a run that the paper reports as n/a
(needle cells of Qwen2.5-7B-Instruct at 32,768 tokens, beyond the model's context window, and
three ContourKV RULER cells at 32,768 tokens on Qwen3 that exceeded GPU memory), or missing:
no run folder under $KVBENCH_RUNS yet. Missing cells are listed in out/missing_cells.csv and
every table script skips them, so the tables can be rebuilt from a partial set of runs. Reads
no outcome metric.
"""

from collections import Counter

import pandas as pd

import kvlib

kvlib.OUT.mkdir(parents=True, exist_ok=True)

cells = kvlib.registered_cells()
print(f"registered cells: {len(cells)} (the paper's main registrations hold 1,742)")

pubs = kvlib.scan_publications()
print(f"run folders found: {len(pubs)}")

by_sha: dict[str, list[dict]] = {}
for p in pubs:
    by_sha.setdefault(p["source_sha256"], []).append(p)

dupes = {k: v for k, v in by_sha.items() if len(v) > 1}
assert not dupes, f"duplicate publications: {dupes}"

# Cells the paper reports as n/a because they exceeded GPU memory.
RESOURCE = {
    "ruler/qwen3-14b/contourkv__s32__len32768",
    "ruler/qwen3-14b/contourkv__s128__len32768",
    "ruler/qwen3-8b/contourkv__s128__len32768",
}

rows = []
status_counter = Counter()
for cell in cells:
    match = by_sha.get(cell["source_sha256"])
    row = dict(cell)
    if match:
        pub = match[0]
        row.update(
            {
                "status": "refusal" if pub["has_refusal"] else "published",
                "dir": pub["dir"],
                "commit": pub["commit"],
            }
        )
        if not pub["has_refusal"]:
            assert pub["has_metrics"], f"publication without metrics: {pub['dir']}"
    else:
        if cell["bench"] == "needle" and cell["model"] == "qwen2.5-7b-instruct" and cell.get("length") == 32768:
            row["status"] = "capacity"
        elif cell["config_key"] in RESOURCE:
            row["status"] = "resource"
        else:
            row["status"] = "missing"
        row.update({"dir": None, "commit": None})
    status_counter[row["status"]] += 1
    rows.append(row)

frame = pd.DataFrame(rows)
frame.to_json(kvlib.OUT / "corpus_index.jsonl", orient="records", lines=True)
print("status counts:", dict(status_counter))
print("paper's run:   {'published': 1657, 'refusal': 30, 'capacity': 52, 'resource': 3}")

missing = frame[frame.status == "missing"]
missing[["config_key", "bench", "model", "method_label", "budget", "record"]].to_csv(
    kvlib.OUT / "missing_cells.csv", index=False
)
if len(missing):
    print(
        f"MISSING: {len(missing)} cells have no run folder under {kvlib.RUNS}; they are listed "
        f"in {kvlib.OUT / 'missing_cells.csv'} and skipped by every table script"
    )
    print(missing.groupby(["bench", "model"]).size().rename("missing cells").to_string())

matched_shas = {c["source_sha256"] for c in cells}
other = [p for p in pubs if p["source_sha256"] not in matched_shas]
print(f"run folders of other registrations (read by the other table scripts): {len(other)}")

# every cell's dataset seed belongs to its registration
for c in cells:
    assert kvlib.RECORD_OF_SEED[c["seed_dataset"]] == c["record"], c["config_key"]
print("seed and registration agree on every cell")
print("INDEX OK" + (" (PARTIAL)" if len(missing) else ""))
