"""Question visibility, part 2: the engine form ranking over document rows only.

Moving the eviction to the document boundary (question_visibility_boundary.py) changes two
things at once: the question no longer attends the uncompressed document, and the scoring
window no longer holds question rows, since at the boundary the last w(T) rows are document
rows. These eight Llama-3.1-8B-Instruct needle cells (question-visibility-window-v1) keep the
joint prefill and change only the scoring window, so the two re-runs split the condition.
Three contrasts per cell, all document-paired, with the estimator of kvlib (B=1000, seed
20260710, 95% percentile CI, noise floor 0.05):

  (i)   window minus joint: the worth of the question rows in the scoring window;
  (ii)  window minus boundary: its negation, boundary minus window, is the worth of the
        question's attention to the uncompressed document;
  (iii) window minus ContourKVEnforced.

The decomposition (window - joint) + (boundary - window) == (boundary - joint) is printed,
not asserted. Pairing is checked on document_sha256; a cell that fails the check is reported
unpaired. Run after needle_tables.py. Writes out/question_visibility_window.csv.
"""

import json
from pathlib import Path

import pandas as pd

import kvlib

OUT = kvlib.OUT
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "llama-3.1-8b-instruct"
BUDGETS = [64, 128]
LENGTHS = [4096, 8192, 16384, 32768]
NOISE_FLOOR = 0.05
PTS = 100.0  # deltas are reported in hit-rate points
# boundary minus joint as reported in the paper (App. D), from question_visibility_boundary.py
BOUNDARY_MINUS_JOINT_PAPER = -87.64


def inventory(tree: Path, glob: str) -> dict:
    """Cells under kvbench/configs keyed by the SHA-256 of their files (experiment_source.sha256)."""
    found = {}
    for path in sorted((tree / "kvbench/configs/needle" / MODEL).glob(glob)):
        exp = json.loads(path.read_text())
        found[kvlib.sha256_file(path)] = {
            "stem": path.stem,
            "budget": exp["budget"]["kept_tokens_per_kv_head"],
            "length": exp["benchmark"]["context_length_tokens"],
            "record": exp["comparison"]["pass_fail_registration_id"],
        }
    return found


def published(store: Path, known: dict) -> dict:
    """(budget, length) -> run folder, for cells with metrics.json."""
    out = {}
    for config in store.rglob("config.json"):
        payload = json.loads(config.read_text())
        sha = payload.get("experiment_source", {}).get("sha256")
        cell = known.get(sha)
        if cell is None or not (config.parent / "metrics.json").is_file():
            continue
        out[(cell["budget"], cell["length"])] = str(config.parent)
    return out


def contrast(mine: pd.DataFrame, other: pd.DataFrame) -> dict:
    """The paired contrast when the documents match, the two-sample contrast otherwise."""
    mine = mine.sort_values("case_id")
    other = other.sort_values("case_id")
    paired = list(mine["document_sha256"]) == list(other["document_sha256"])
    stats = (kvlib.paired_contrast if paired else kvlib.unpaired_contrast)(
        mine["hit"].to_numpy(float), other["hit"].to_numpy(float)
    )
    return {
        **stats,
        "verdict": kvlib.verdict(
            stats["delta"], stats["ci_lo"], stats["ci_hi"], NOISE_FLOOR
        ),
        "docs_identical": paired,
    }


def line(label: str, stats: dict, extra: str = "") -> str:
    return (
        f"  {label:<34} {PTS * stats['delta']:+7.2f} "
        f"[{PTS * stats['ci_lo']:+7.2f}, {PTS * stats['ci_hi']:+7.2f}]  "
        f"{stats['verdict']:<22}{extra}"
    )


def pooled(frame: pd.DataFrame, column: str = "delta") -> dict:
    """Cell-cluster mean of the per-cell deltas, in points."""
    return kvlib.cell_cluster_mean(frame[column].to_numpy(float) * PTS)


# ---------------------------------------------------------------- the four families
mine_cells = published(kvlib.RUNS, inventory(kvlib.TREE, "contourkv_engine_doc_window__*.json"))
boundary_cells = published(kvlib.RUNS, inventory(kvlib.TREE, "contourkv_engine_doc_boundary__*.json"))
enforced_cells = published(kvlib.RUNS, inventory(kvlib.TREE, "contourkv_enforced__*.json"))
field = pd.read_parquet(kvlib.OUT / "needle_docs.parquet")
engine_field = field[(field.method == "ContourKVEngine") & (field.model == MODEL)]

print("=" * 96)
print("QUESTION VISIBILITY: ranking over document rows (question-visibility-window-v1)")
print(f"  model {MODEL}; s {BUDGETS}; lengths {LENGTHS}")
print(f"  window cells published: {len(mine_cells)}/8")
print(f"  boundary cells found: {len(boundary_cells)}; ContourKVEnforced cells found: {len(enforced_cells)}; "
      f"ContourKVEngine rows: {len(engine_field)}")
print("  estimator: paired document bootstrap, B=1000, seed 20260710, noise floor 0.05")
print("=" * 96)

rows = []
for budget in BUDGETS:
    for length in LENGTHS:
        key = (budget, length)
        if key not in mine_cells:
            print(f"\ns{budget} len{length}: NOT PUBLISHED")
            continue
        mine = kvlib.read_needle_cell(mine_cells[key])["frame"]
        joint = engine_field[
            (engine_field.budget == budget) & (engine_field.length == length)
        ]
        boundary = (
            kvlib.read_needle_cell(boundary_cells[key])["frame"] if key in boundary_cells else None
        )
        enforced = (
            kvlib.read_needle_cell(enforced_cells[key])["frame"]
            if key in enforced_cells
            else None
        )
        mib = 1024.0 * 1024.0
        print(f"\ns{budget} len{length}   n={len(mine)}  window hit={mine['hit'].mean():.4f}"
              + (f"  joint hit={joint['hit'].mean():.4f}" if len(joint) else "")
              + (f"  boundary hit={boundary['hit'].mean():.4f}" if boundary is not None else "")
              + (f"  enforced hit={enforced['hit'].mean():.4f}" if enforced is not None else ""))
        print(f"  realized cache MiB: window={mine['bytes_final'].mean() / mib:.1f}"
              + (f"  joint={joint['bytes_final'].mean() / mib:.1f}" if len(joint) else "")
              + (f"  boundary={boundary['bytes_final'].mean() / mib:.1f}" if boundary is not None else "")
              + (f"  enforced={enforced['bytes_final'].mean() / mib:.1f}" if enforced is not None else ""))
        row = {"budget": budget, "length": length, "n": len(mine),
               "window": float(mine["hit"].mean()),
               "window_mib": float(mine["bytes_final"].mean()) / mib}
        if len(joint):
            stats = contrast(mine, joint)
            print(line("(i)   vs joint (scoring window)", stats,
                       "" if stats["docs_identical"] else "  [UNPAIRED]"))
            row.update({"joint": float(joint["hit"].mean()),
                        "joint_mib": float(joint["bytes_final"].mean()) / mib,
                        "delta_vs_joint": stats["delta"],
                        "ci_lo_vs_joint": stats["ci_lo"],
                        "ci_hi_vs_joint": stats["ci_hi"],
                        "verdict_vs_joint": stats["verdict"],
                        "paired_vs_joint": stats["docs_identical"]})
        if boundary is not None:
            stats = contrast(mine, boundary)
            print(line("(ii)  vs boundary (attention)", stats,
                       "" if stats["docs_identical"] else "  [UNPAIRED]"))
            row.update({"boundary": float(boundary["hit"].mean()),
                        "boundary_mib": float(boundary["bytes_final"].mean()) / mib,
                        "delta_vs_boundary": stats["delta"],
                        "ci_lo_vs_boundary": stats["ci_lo"],
                        "ci_hi_vs_boundary": stats["ci_hi"],
                        "verdict_vs_boundary": stats["verdict"],
                        "paired_vs_boundary": stats["docs_identical"]})
        if enforced is not None:
            stats = contrast(mine, enforced)
            print(line("(iii) vs ContourKVEnforced", stats,
                       "" if stats["docs_identical"] else "  [UNPAIRED]"))
            row.update({"enforced": float(enforced["hit"].mean()),
                        "enforced_mib": float(enforced["bytes_final"].mean()) / mib,
                        "delta_vs_enforced": stats["delta"],
                        "ci_lo_vs_enforced": stats["ci_lo"],
                        "ci_hi_vs_enforced": stats["ci_hi"],
                        "verdict_vs_enforced": stats["verdict"],
                        "paired_vs_enforced": stats["docs_identical"]})
        # boundary vs joint, recomputed here so the decomposition closes on one set of cells
        if len(joint) and boundary is not None:
            parent = contrast(boundary, joint)
            print(line("  boundary vs joint", parent,
                       "" if parent["docs_identical"] else "  [UNPAIRED]"))
            row.update({"delta_boundary_vs_joint": parent["delta"],
                        "verdict_boundary_vs_joint": parent["verdict"]})
        rows.append(row)

frame = pd.DataFrame(rows)
frame.to_csv(OUT / "question_visibility_window.csv", index=False)

print("\n" + "=" * 96)
print("POOLED (cell-cluster mean over the published cells, hit-rate points)")
print("=" * 96)
summaries = {}
for column, label in [
    ("delta_vs_joint", "(i)   window MINUS joint  (question rows in the scoring window)"),
    ("delta_vs_boundary", "(ii)  window MINUS boundary  (attention to the uncompressed document)"),
    ("delta_vs_enforced", "(iii) window MINUS ContourKVEnforced"),
    ("delta_boundary_vs_joint", "boundary MINUS joint  (both changes)"),
]:
    if column not in frame or frame[column].isna().all():
        continue
    sub = frame.dropna(subset=[column])
    agg = pooled(sub, column)
    summaries[column] = agg
    print(f"  {label:<60} {agg['mean']:+7.2f} "
          f"[{agg['ci_lo']:+7.2f}, {agg['ci_hi']:+7.2f}] over {agg['n_cells']} cells")
    for budget in BUDGETS:
        strat = sub[sub.budget == budget]
        if len(strat):
            one = pooled(strat, column)
            print(f"      s{budget:<4} {one['mean']:+7.2f} "
                  f"[{one['ci_lo']:+7.2f}, {one['ci_hi']:+7.2f}] over {one['n_cells']} cells")

print("\n" + "=" * 96)
print("DECOMPOSITION (printed, not asserted)")
print("=" * 96)
if {"delta_vs_joint", "delta_vs_boundary"} <= set(summaries):
    window_part = summaries["delta_vs_joint"]["mean"]          # window - joint
    attention_part = -summaries["delta_vs_boundary"]["mean"]   # boundary - window
    total = window_part + attention_part
    print(f"  scoring window  (window - joint)        = {window_part:+7.2f} pts")
    print(f"  attention       (boundary - window)     = {attention_part:+7.2f} pts")
    print(f"  sum                                     = {total:+7.2f} pts")
    if "delta_boundary_vs_joint" in summaries:
        measured = summaries["delta_boundary_vs_joint"]["mean"]
        print(f"  measured (boundary - joint)             = {measured:+7.2f} pts "
              f"(residual {total - measured:+.2f})")
    print(f"  paper (boundary - joint)                = {BOUNDARY_MINUS_JOINT_PAPER:+7.2f} pts "
          f"(residual {total - BOUNDARY_MINUS_JOINT_PAPER:+.2f})")
    denom = abs(total) if abs(total) > 1e-9 else 1.0
    print(f"  shares: scoring window {100.0 * window_part / denom:5.1f}%, "
          f"attention {100.0 * attention_part / denom:5.1f}% of the sum")

print("\n" + "=" * 96)
print("SUMMARY")
print("=" * 96)
for column, label in [
    ("delta_vs_joint", "SCORING WINDOW (window minus joint prefill)"),
    ("delta_vs_boundary", "ATTENTION (window minus boundary; the worth is its negation)"),
    ("delta_vs_enforced", "AGAINST ContourKVEnforced (window minus ContourKVEnforced)"),
]:
    if column in summaries:
        agg = summaries[column]
        print(f"  {label}: {agg['mean']:+.2f} pts "
              f"[{agg['ci_lo']:+.2f}, {agg['ci_hi']:+.2f}], {agg['n_cells']} cells")
if len(frame):
    print(f"\n  LEVELS: window {PTS * frame['window'].min():.1f}-{PTS * frame['window'].max():.1f}%"
          + (f"  joint {PTS * frame['joint'].min():.1f}-{PTS * frame['joint'].max():.1f}%"
             if "joint" in frame else "")
          + (f"  boundary {PTS * frame['boundary'].min():.1f}-{PTS * frame['boundary'].max():.1f}%"
             if "boundary" in frame else "")
          + (f"  enforced {PTS * frame['enforced'].min():.1f}-{PTS * frame['enforced'].max():.1f}%"
             if "enforced" in frame else ""))
print(f"\nwrote {OUT / 'question_visibility_window.csv'}")
