from __future__ import annotations

from pathlib import Path

import pytest

from kvbench.gates.environment import (
    GateFailure,
    assert_no_owned_symlinks,
    scan_for_secrets,
    validate_layout,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

_EXPECTED = ("presses", "engine", "runner", "configs", "launchers", "tables", "gates", "tests")


def _expected_layout(root: Path) -> None:
    (root / "README.md").write_text("test-only\n", encoding="utf-8")
    for name in _EXPECTED:
        (root / name).mkdir()
        (root / name / "README.md").write_text("test-only\n", encoding="utf-8")
    for name in ("longbench", "ruler", "needle"):
        directory = root / "configs" / name
        directory.mkdir()
        (directory / "README.md").write_text("test-only\n", encoding="utf-8")


def test_repository_layout_and_readmes_are_complete() -> None:
    validate_layout(REPO_ROOT / "kvbench")
    assert_no_owned_symlinks(REPO_ROOT / "kvbench")


def test_sabotage_missing_readme_is_rejected(tmp_path: Path) -> None:
    _expected_layout(tmp_path)
    (tmp_path / "engine" / "README.md").unlink()
    with pytest.raises(GateFailure, match="engine/README.md"):
        validate_layout(tmp_path)


def test_sabotage_root_readme_is_required(tmp_path: Path) -> None:
    with pytest.raises(GateFailure, match="README.md"):
        validate_layout(tmp_path)


def test_new_directories_and_caches_are_allowed(tmp_path: Path) -> None:
    _expected_layout(tmp_path)
    (tmp_path / "configs" / "future-model").mkdir()
    (tmp_path / "runner" / "__pycache__").mkdir()
    validate_layout(tmp_path)


def test_sabotage_owned_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "external.txt"
    target.write_text("test-only\n", encoding="utf-8")
    link = tmp_path / "kvbench" / "linked.txt"
    link.parent.mkdir()
    link.symlink_to(target)
    with pytest.raises(GateFailure, match="symlink"):
        assert_no_owned_symlinks(tmp_path / "kvbench")


def test_owned_files_contain_no_secret_values() -> None:
    scan_for_secrets(REPO_ROOT / "kvbench")


def test_sabotage_token_shaped_value_is_rejected(tmp_path: Path) -> None:
    planted = tmp_path / "planted.yaml"
    planted.write_text("h" + "f_" + "a" * 30, encoding="utf-8")
    with pytest.raises(GateFailure, match="credential-shaped"):
        scan_for_secrets(tmp_path)


def test_output_data_is_ignored_but_its_readme_is_not() -> None:
    lines = (
        (REPO_ROOT / "kvbench" / "analysis" / ".gitignore").read_text(encoding="utf-8").splitlines()
    )
    assert "out/*" in lines
    assert "!out/README.md" in lines
