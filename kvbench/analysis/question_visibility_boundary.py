"""Question visibility, part 1: the engine form evicting at the document boundary.

ContourKVEngine evicts at the end of the joint prefill, so the question has attended the
uncompressed document and its rows are in the scoring window. These eight Llama-3.1-8B-Instruct
needle cells (question-visibility-boundary-v1) move the eviction to the document boundary,
before the question is prefilled. Two contrasts per cell, both document-paired, with the
estimator of kvlib (B=1000, seed 20260710, 95% percentile CI, noise floor 0.05):

  (a) boundary minus joint: the same rule in two conditions, so the difference is the
      worth of the condition;
  (b) boundary minus ContourKVEnforced: two realizations in the same condition.

Pairing is checked on document_sha256; a cell that fails the check is reported unpaired.
Run after needle_tables.py. Writes out/question_visibility_boundary.csv.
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


# ---------------------------------------------------------------- the three families
mine_cells = published(kvlib.RUNS, inventory(kvlib.TREE, "contourkv_engine_doc_boundary__*.json"))
enforced_cells = published(kvlib.RUNS, inventory(kvlib.TREE, "contourkv_enforced__*.json"))
field = pd.read_parquet(kvlib.OUT / "needle_docs.parquet")
engine_field = field[(field.method == "ContourKVEngine") & (field.model == MODEL)]

print("=" * 96)
print("QUESTION VISIBILITY: eviction at the document boundary (question-visibility-boundary-v1)")
print(f"  model {MODEL}; s {BUDGETS}; lengths {LENGTHS}")
print(f"  boundary cells published: {len(mine_cells)}/8")
print(f"  ContourKVEnforced cells found: {len(enforced_cells)}; "
      f"ContourKVEngine rows: {len(engine_field)}")
print("  estimator: paired document bootstrap, B=1000, seed 20260710, noise floor 0.05")
print("=" * 96)

rows, levels = [], []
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
        enforced = (
            kvlib.read_needle_cell(enforced_cells[key])["frame"]
            if key in enforced_cells
            else None
        )
        mib = 1024.0 * 1024.0
        print(f"\ns{budget} len{length}   n={len(mine)}  "
              f"boundary hit={mine['hit'].mean():.4f}"
              + (f"  joint hit={joint['hit'].mean():.4f}" if len(joint) else "")
              + (f"  enforced hit={enforced['hit'].mean():.4f}" if enforced is not None else ""))
        print(f"  realized cache MiB: boundary={mine['bytes_final'].mean() / mib:.1f}"
              + (f"  joint={joint['bytes_final'].mean() / mib:.1f}" if len(joint) else "")
              + (f"  enforced={enforced['bytes_final'].mean() / mib:.1f}" if enforced is not None else ""))
        row = {"budget": budget, "length": length, "n": len(mine),
               "boundary": float(mine["hit"].mean()),
               "boundary_mib": float(mine["bytes_final"].mean()) / mib}
        if len(joint):
            stats = contrast(mine, joint)
            print(line("vs joint (condition)", stats,
                       "" if stats["docs_identical"] else "  [UNPAIRED]"))
            row.update({"joint": float(joint["hit"].mean()),
                        "joint_mib": float(joint["bytes_final"].mean()) / mib,
                        "delta_vs_joint": stats["delta"],
                        "ci_lo_vs_joint": stats["ci_lo"],
                        "ci_hi_vs_joint": stats["ci_hi"],
                        "verdict_vs_joint": stats["verdict"],
                        "paired_vs_joint": stats["docs_identical"]})
        if enforced is not None:
            stats = contrast(mine, enforced)
            print(line("vs ContourKVEnforced (realization)", stats,
                       "" if stats["docs_identical"] else "  [UNPAIRED]"))
            row.update({"enforced": float(enforced["hit"].mean()),
                        "enforced_mib": float(enforced["bytes_final"].mean()) / mib,
                        "delta_vs_enforced": stats["delta"],
                        "ci_lo_vs_enforced": stats["ci_lo"],
                        "ci_hi_vs_enforced": stats["ci_hi"],
                        "verdict_vs_enforced": stats["verdict"],
                        "paired_vs_enforced": stats["docs_identical"]})
        # for context: joint vs ContourKVEnforced, which differ in condition and realization
        if len(joint) and enforced is not None:
            context = contrast(joint, enforced)
            print(line("  [context] joint vs enforced", context,
                       "" if context["docs_identical"] else "  [UNPAIRED]"))
            row.update({"delta_joint_vs_enforced": context["delta"],
                        "verdict_joint_vs_enforced": context["verdict"]})
        rows.append(row)
        levels.append(row)

frame = pd.DataFrame(rows)
frame.to_csv(OUT / "question_visibility_boundary.csv", index=False)

print("\n" + "=" * 96)
print("POOLED (cell-cluster mean over the published cells, hit-rate points)")
print("=" * 96)
summaries = {}
for column, label in [
    ("delta_vs_joint", "boundary MINUS joint  (the condition, same rule)"),
    ("delta_vs_enforced", "boundary MINUS ContourKVEnforced  (realization, same condition)"),
    ("delta_joint_vs_enforced", "[context] joint MINUS ContourKVEnforced"),
]:
    if column not in frame or frame[column].isna().all():
        continue
    sub = frame.dropna(subset=[column])
    agg = pooled(sub, column)
    summaries[column] = agg
    print(f"  {label:<56} {agg['mean']:+7.2f} "
          f"[{agg['ci_lo']:+7.2f}, {agg['ci_hi']:+7.2f}] over {agg['n_cells']} cells")
    for budget in BUDGETS:
        strat = sub[sub.budget == budget]
        if len(strat):
            one = pooled(strat, column)
            print(f"      s{budget:<4} {one['mean']:+7.2f} "
                  f"[{one['ci_lo']:+7.2f}, {one['ci_hi']:+7.2f}] over {one['n_cells']} cells")

print("\n" + "=" * 96)
print("SUMMARY")
print("=" * 96)
if "delta_vs_joint" in summaries:
    agg = summaries["delta_vs_joint"]
    print(f"  CONDITION (same rule, boundary minus joint prefill): "
          f"{agg['mean']:+.2f} pts [{agg['ci_lo']:+.2f}, {agg['ci_hi']:+.2f}], "
          f"{agg['n_cells']} cells")
if "delta_vs_enforced" in summaries:
    agg = summaries["delta_vs_enforced"]
    print(f"  REALIZATION (same condition, boundary minus ContourKVEnforced): "
          f"{agg['mean']:+.2f} pts [{agg['ci_lo']:+.2f}, {agg['ci_hi']:+.2f}], "
          f"{agg['n_cells']} cells")
print(f"\nwrote {OUT / 'question_visibility_boundary.csv'}")
