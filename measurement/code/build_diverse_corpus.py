"""Materialise a fixed, content-diverse corpus for the content-diversity run (input diversity).

Run ONCE with internet access; writes text files under ``data/diverse/`` so
capture jobs read them from disk (compute nodes may lack internet, and this pins the exact inputs
for reproducibility). Three content types, each a plain-text blob:

  prose  -- English encyclopaedic prose      (Salesforce/wikitext-103)
  code   -- real source files                (bigcode/the-stack-smol-xl, ungated)
  multi  -- non-English (French) prose        (wikimedia/wikipedia 20231101.fr)

``capture.load_diverse_chunks`` tokenises these and interleaves fixed-length chunks across the three.
The release ships prose.txt and multi.txt; code.txt (third-party source files under their own
licenses) is not redistributed -- this script regenerates it. Each rebuilt file is checked against its
sha256 in measurement/RUNS.md; a shipped file that would change is not overwritten unless ``--force``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

import paths

TARGET_CHARS = 400_000                      # per source: ample for several 4096-token chunks
OUT = os.path.join(paths.DATA, "diverse")
EXPECTED_SHA256 = {                         # the sha256 of each file in RUNS.md (the inputs of the paper's runs)
    "prose": "abc085e17ff651aade9a3f7726c7ad2ec00b4c562498d952ec7744736d263b63",
    "code":  "8b616f466c29671dbbd31e7b5a79f5fcfe1ec07e8cc58b1daa8bdc75843d61af",
    "multi": "03f988e0d6db4ca06e7ecf010a77ba0ce6fb4e54b834567861b5dfdda0c504d3",
}
SHIPPED = ("prose", "multi")                # code.txt is not redistributed


def _take(stream, field, target):
    buf = []
    total = 0
    for ex in stream:
        t = ex.get(field) or ""
        if not t.strip():
            continue
        buf.append(t)
        total += len(t)
        if total >= target:
            break
    return "\n\n".join(buf)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild data/diverse/ from pinned dataset revisions.")
    ap.add_argument("--force", action="store_true",
                    help="overwrite a shipped file even when the rebuilt text differs from its RUNS.md sha256")
    args = ap.parse_args(argv)
    from datasets import load_dataset
    os.makedirs(OUT, exist_ok=True)

    sources = {
        "prose": lambda: load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                                      split="test", streaming=True,
                                      revision="b08601e04326c79dfdd32d625aee71d232d685c3"),
        "code":  lambda: load_dataset("bigcode/the-stack-smol-xl", split="train", streaming=True,
                                      revision="e782ebf35c7e4cafccb08ca680b0a76706533067"),
        "multi": lambda: load_dataset("wikimedia/wikipedia", "20231101.fr",
                                      split="train", streaming=True,
                                      revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa"),
    }
    fields = {"prose": "text", "code": "content", "multi": "text"}

    for name, loader in sources.items():
        data = _take(loader(), fields[name], TARGET_CHARS).encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        path = os.path.join(OUT, f"{name}.txt")
        if digest != EXPECTED_SHA256[name]:
            msg = f"{name}.txt: rebuilt sha256 {digest} differs from RUNS.md ({EXPECTED_SHA256[name]})"
            if name in SHIPPED and os.path.exists(path) and not args.force:
                raise SystemExit(msg + f"; refusing to overwrite the shipped {path} (pass --force to overwrite)")
            print("WARNING: " + msg, file=sys.stderr)
        with open(path, "wb") as f:
            f.write(data)
        print(f"wrote {path}: {len(data)} bytes, sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
