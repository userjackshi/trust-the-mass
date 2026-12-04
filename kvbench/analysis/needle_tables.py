"""Needle tables: per-cell hit rates and every same-condition method contrast.

Outputs:
  out/needle_cells.csv      per-cell hit rates, per-depth rates, bytes
  out/needle_docs.parquet   per-document hits, the input of every paired contrast
  out/needle_contrasts.csv  every same-condition method contrast (paired within a
                            registration, two-sample across registrations, B=1000,
                            seed 20260710)
  out/needle_na_rows.csv    cells reported as n/a
"""

import itertools
import json

import numpy as np
import pandas as pd

import kvlib

# Column sets, so that every output is written (empty) even when no needle cell has a run.
CELL_COLUMNS = ["model", "method", "record", "length", "budget", "n_documents", "hit_rate",
                "bytes_final_mean", "bytes_peak_mean", "bytes_before_mean"]
DOC_COLUMNS = ["case_id", "case_index", "depth", "document_sha256", "hit", "bytes_final",
               "bytes_peak", "bytes_before", "model", "method", "length", "budget", "record"]
CONTRAST_COLUMNS = ["model", "length", "budget", "method_a", "record_a", "method_b", "record_b",
                    "delta", "ci_lo", "ci_hi", "n", "pairing", "verdict_a_minus_b"]

index = kvlib.load_index()
needle = index[(index.bench == "needle")].copy()
published = needle[needle.status == "published"]
print(f"needle cells: {len(needle)} registered, {len(published)} published")

cell_rows = []
doc_frames = []
for _, cell in published.iterrows():
    got = kvlib.read_needle_cell(cell["dir"])
    frame = got["frame"]
    frame["model"] = cell["model"]
    frame["method"] = cell["method_label"]
    frame["length"] = int(cell["length"])
    frame["budget"] = int(cell["budget"])
    frame["record"] = cell["record"]
    doc_frames.append(frame)
    depth_rates = frame.groupby("depth")["hit"].mean()
    row = {
        "model": cell["model"],
        "method": cell["method_label"],
        "record": cell["record"],
        "length": int(cell["length"]),
        "budget": int(cell["budget"]),
        "n_documents": len(frame),
        "hit_rate": float(frame["hit"].mean()),
        "bytes_final_mean": float(frame["bytes_final"].mean()),
        "bytes_peak_mean": float(frame["bytes_peak"].mean()),
        "bytes_before_mean": (
            float(frame["bytes_before"].mean()) if frame["bytes_before"].notna().any() else None
        ),
    }
    for depth, rate in depth_rates.items():
        row[f"depth_{depth:g}"] = float(rate)
    cell_rows.append(row)

cells_frame = pd.DataFrame(cell_rows) if cell_rows else pd.DataFrame(columns=CELL_COLUMNS)
cells_frame.to_csv(kvlib.OUT / "needle_cells.csv", index=False)
docs = (
    pd.concat(doc_frames, ignore_index=True) if doc_frames else pd.DataFrame(columns=DOC_COLUMNS)
)
docs.to_parquet(kvlib.OUT / "needle_docs.parquet")
print(f"documents read: {len(docs)}  (cells x 90)")

# refusal, capacity and resource cells become n/a rows beside the tables
na_rows = needle[needle.status != "published"][
    ["model", "method_label", "record", "length", "budget", "status"]
]
na_rows.to_csv(kvlib.OUT / "needle_na_rows.csv", index=False)

# ---------------------------------------------------------------- contrasts
contrast_rows = []
for (model, length, budget), grp in docs.groupby(["model", "length", "budget"]):
    per_method = {}
    for (method, record), sub in grp.groupby(["method", "record"]):
        sub = sub.sort_values("case_id")
        per_method[(method, record)] = sub
    keys = sorted(per_method.keys())
    for (ma, ra), (mb, rb) in itertools.combinations(keys, 2):
        a, b = per_method[(ma, ra)], per_method[(mb, rb)]
        if ra == rb:
            assert list(a["case_id"]) == list(b["case_id"]), (model, length, budget, ma, mb)
            assert list(a["document_sha256"]) == list(b["document_sha256"])
            stats = kvlib.paired_contrast(
                a["hit"].to_numpy(float), b["hit"].to_numpy(float)
            )
        else:
            assert set(a["case_id"]).isdisjoint(set(b["case_id"])), (
                "cells of different registrations share documents",
                model, length, budget, ma, mb,
            )
            stats = kvlib.unpaired_contrast(
                a["hit"].to_numpy(float), b["hit"].to_numpy(float)
            )
        contrast_rows.append(
            {
                "model": model,
                "length": length,
                "budget": budget,
                "method_a": ma,
                "record_a": ra,
                "method_b": mb,
                "record_b": rb,
                **stats,
                "verdict_a_minus_b": kvlib.verdict(
                    stats["delta"], stats["ci_lo"], stats["ci_hi"], noise_floor=0.05
                ),
            }
        )

contrasts = (
    pd.DataFrame(contrast_rows) if contrast_rows else pd.DataFrame(columns=CONTRAST_COLUMNS)
)
contrasts.to_csv(kvlib.OUT / "needle_contrasts.csv", index=False)
print(f"contrasts computed: {len(contrasts)}")
paired_n = int((contrasts.pairing == "paired").sum())
print(f"  paired {paired_n}, unpaired {len(contrasts) - paired_n}")
print("NEEDLE TABLES OK")
