"""Shared test fixtures.

Outbound network is blocked for the whole session: tests must use local files,
not live Yahoo downloads. The reported multi-factor book is built once and
shared by tests/test_reported_book.py and tests/test_constraint_binding.py;
tests must not mutate the returned frames.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.network_guard import install as install_network_guard
from tests.network_guard import uninstall as uninstall_network_guard


@pytest.fixture(scope="session", autouse=True)
def _block_outbound_network():
    install_network_guard()
    try:
        yield
    finally:
        uninstall_network_guard()


@pytest.fixture(scope="session")
def reported_book():
    """(results, held weights) of the reported multi-factor book; writes nothing."""
    from src.backtests.factor_backtests import build_reported_multi_factor_book

    return build_reported_multi_factor_book()


@pytest.fixture(scope="session")
def reported_book_constrained(reported_book):
    """Paper guardrails on the reported book, with and without per-name vol sizing."""
    from src.config import DAILY_RETURNS_PATH, PRICE_DATA_PATH, VOLUME_DATA_PATH
    from src.data.io import load_price_data
    from src.portfolio import constrain_weight_history
    from src.portfolio.constraints import load_optional_volume_data
    from src.reporting.summary import load_factor_frame

    _, weights = reported_book
    prices = load_price_data(PRICE_DATA_PATH)
    volumes = load_optional_volume_data(VOLUME_DATA_PATH)
    return {
        "with_vol": constrain_weight_history(
            weights, daily_returns=load_factor_frame(DAILY_RETURNS_PATH), prices=prices, volumes=volumes),
        "without_vol": constrain_weight_history(weights, daily_returns=None, prices=prices, volumes=volumes),
    }


# Operator-local paper state must never be written by the test suite. The
# backup/restore CLI tests used to restore a dummy archive into the checkout
# (root defaulted to the working directory), replacing results/paper/,
# data/paper/ and the simulated broker state. Compare content hashes before and
# after the session so a future leak fails the run instead of silently
# replacing the local paper account.
_CHECKOUT_STATE_DIRS = ("results/paper", "data/paper", "results/simulation", "backups", "results/operations")


def _checkout_state_snapshot() -> dict[str, str]:
    import hashlib

    root = Path(__file__).resolve().parents[1]
    snapshot: dict[str, str] = {}
    for name in _CHECKOUT_STATE_DIRS:
        base = root / name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                snapshot[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


@pytest.fixture(scope="session", autouse=True)
def _checkout_paper_state_untouched():
    before = _checkout_state_snapshot()
    yield
    after = _checkout_state_snapshot()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    assert not changed, (
        "tests changed operator-local paper state in the checkout: "
        + ", ".join(changed)
        + ". Point the command at a temporary directory (e.g. paper_backup.py --root TMP)."
    )
