from __future__ import annotations

import importlib.metadata


def test_pinned_core_runtime_and_press_classes_import_on_cpu() -> None:
    import kvpress
    import numpy
    import torch
    import transformers
    from kvpress import (
        AdaKVPress,
        CriticalKVPress,
        DuoAttentionPress,
        KeyDiffPress,
        KnormPress,
        PyramidKVPress,
        SnapKVPress,
        StreamingLLMPress,
        TOVAPress,
    )

    assert kvpress is not None
    assert importlib.metadata.version("kvpress") == "0.5.4"
    assert torch.tensor([1], device="cpu").item() == 1
    assert numpy.__version__ == "2.5.0"
    # The lock installs the CUDA 12.6 build (2.11.0+cu126); CPU-only builds report 2.11.0.
    assert torch.__version__.split("+")[0] == "2.11.0"
    assert transformers.__version__ == "5.2.0"
    assert len(
        (
            AdaKVPress,
            CriticalKVPress,
            DuoAttentionPress,
            KeyDiffPress,
            KnormPress,
            PyramidKVPress,
            SnapKVPress,
            StreamingLLMPress,
            TOVAPress,
        )
    ) == 9

