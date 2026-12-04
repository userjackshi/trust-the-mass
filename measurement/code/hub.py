"""Model revision and device options shared by every GPU capture script.

Each driver calls ``add_args(parser)`` and, after parsing, ``configure(args)``; model loading then
passes ``**rev()`` to every ``from_pretrained`` call and picks its device with ``device()``.

  --revision REV   Hugging Face revision (commit sha, tag or branch) for the model, its config and its
                   tokenizer. Default: none, i.e. the repository's main branch, which is what the
                   paper's runs loaded (RUNS.md lists the commit main pointed to for every model).
  --device DEV     auto | cuda | mps | cpu. ``auto`` keeps the rule of the paper's runs: cuda when available,
                   else cpu. ``mps`` (Apple GPUs) must be asked for explicitly; it is untested.

Without the flags, or when ``configure`` is never called (unit tests), behaviour is the original:
no revision argument and the cuda-else-cpu device.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

_REVISION: Optional[str] = None
_DEVICE: str = "auto"


def add_args(ap, revision: bool = True) -> None:
    if revision:
        ap.add_argument("--revision", default=None,
                        help="Hub revision (commit sha/tag/branch) of --model; default: its main branch")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"),
                    help="auto = cuda if available else cpu (as in the paper's runs); mps is opt-in")


def configure(args: Any) -> None:
    global _REVISION, _DEVICE
    _REVISION = getattr(args, "revision", None) or None
    _DEVICE = getattr(args, "device", None) or "auto"


def device() -> str:
    import torch

    if _DEVICE == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if _DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if _DEVICE == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("--device mps requested but MPS is not available")
    return _DEVICE


def rev() -> Dict[str, str]:
    """``from_pretrained`` keyword arguments: ``{"revision": REV}`` when one was given, else none."""
    return {"revision": _REVISION} if _REVISION else {}


__all__ = ["add_args", "configure", "device", "rev"]
