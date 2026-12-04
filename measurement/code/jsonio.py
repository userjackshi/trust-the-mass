"""Measurement-JSON I/O with transparent gzip support.

The 3-document runs are plain ``runs/heads_<tag>/heads.json``; runs written
with ``--gzip-out`` / ``--gzip`` (the 20-document runs and Qwen3-14B in
RUNS.md) are ``heads.json.gz`` (to keep runs/ small). Callers load through
this module so either form works at every site; the sniff reads the gzip
magic bytes rather than trusting the suffix.
"""

import gzip
import json
import os

GZIP_MAGIC = b"\x1f\x8b"


def open_maybe_gz(path, mode="rt"):
    """Open ``path`` for text reading, transparently decompressing gzip."""
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == GZIP_MAGIC:
        return gzip.open(path, mode)
    return open(path, mode)


def resolve_run_json(path):
    """Return ``path`` if it exists, else ``path + '.gz'`` if that exists.

    Lets PROVENANCE tuples keep the plain ``heads.json`` relpath while a
    run directory holds only the compressed form.
    """
    if os.path.exists(path):
        return path
    gz = path + ".gz"
    if os.path.exists(gz):
        return gz
    return path


def load_json(path):
    """``json.load`` over :func:`open_maybe_gz` on :func:`resolve_run_json`."""
    with open_maybe_gz(resolve_run_json(path)) as fh:
        return json.load(fh)
