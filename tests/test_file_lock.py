from __future__ import annotations

import pytest

from src.file_lock import exclusive_file_lock


def test_exclusive_file_lock_rejects_a_second_holder(tmp_path):
    path = tmp_path / "run.lock"
    with exclusive_file_lock(path, "busy"):
        with pytest.raises(RuntimeError, match="busy"):
            with exclusive_file_lock(path, "busy"):
                pass


def test_exclusive_file_lock_can_be_reacquired(tmp_path):
    path = tmp_path / "run.lock"
    with exclusive_file_lock(path, "busy"):
        pass
    with exclusive_file_lock(path, "busy"):
        pass
