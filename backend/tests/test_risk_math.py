from decimal import Decimal
from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect

from core.risk_math import (
    calculate_max_loss_amount,
    calculate_max_loss_percentage,
    percentage_to_decimal_fraction,
    resolve_effective_loss_bounds,
)


def test_calculate_max_loss_percentage_and_amount_consistency():
    pct = calculate_max_loss_percentage(10000, 100000)
    assert pct == Decimal("10.00")

    scaled_amt = calculate_max_loss_amount(200000, pct)
    assert scaled_amt == Decimal("20000.00")


def test_percentage_to_decimal_fraction():
    assert percentage_to_decimal_fraction(10) == pytest.approx(0.10)
    assert percentage_to_decimal_fraction(25.5) == pytest.approx(0.255)


def test_resolve_effective_loss_bounds_with_stored_percentage():
    amt1, pct1, frac1 = resolve_effective_loss_bounds(100000, 10000, 10)
    assert amt1 == Decimal("10000.00")
    assert pct1 == Decimal("10.00")
    assert frac1 == pytest.approx(0.10)

    # Doubling investment amount preserves 10% and scales max loss amount to 20,000
    amt2, pct2, frac2 = resolve_effective_loss_bounds(200000, 10000, 10)
    assert amt2 == Decimal("20000.00")
    assert pct2 == Decimal("10.00")
    assert frac2 == pytest.approx(0.10)


def test_resolve_effective_loss_bounds_legacy_null_percentage():
    amt, pct, frac = resolve_effective_loss_bounds(200000, 10000, None)
    assert amt == Decimal("10000.00")
    assert pct == Decimal("5.00")
    assert frac == pytest.approx(0.05)


@pytest.mark.parametrize(
    "loss,inv",
    [(0, 100000), (-500, 100000), (10000, 0), (10000, -1), (150000, 100000)],
)
def test_calculate_max_loss_percentage_rejects_invalid_inputs(loss, inv):
    with pytest.raises(ValueError):
        calculate_max_loss_percentage(loss, inv)


@pytest.mark.parametrize(
    "inv,pct",
    [(0, 10), (-100, 10), (100000, 0), (100000, -5), (100000, 101)],
)
def test_calculate_max_loss_amount_rejects_invalid_inputs(inv, pct):
    with pytest.raises(ValueError):
        calculate_max_loss_amount(inv, pct)


def test_alembic_migration_upgrade_and_downgrade_is_reversible(tmp_path, monkeypatch):
    backend_dir = Path(__file__).resolve().parent.parent
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file}"

    monkeypatch.setenv("DATABASE_URL", db_url)
    import core.config as cfg
    monkeypatch.setattr(cfg.settings, "DATABASE_URL", db_url)

    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))

    command.upgrade(alembic_cfg, "head")
    engine = create_engine(db_url)
    cols_after_up = {c["name"] for c in inspect(engine).get_columns("risk_profiles")}
    assert "max_loss_percentage" in cols_after_up

    command.downgrade(alembic_cfg, "a68422948337")
    cols_after_down = {c["name"] for c in inspect(engine).get_columns("risk_profiles")}
    assert "max_loss_percentage" not in cols_after_down

    command.upgrade(alembic_cfg, "head")
    cols_after_reup = {c["name"] for c in inspect(engine).get_columns("risk_profiles")}
    assert "max_loss_percentage" in cols_after_reup
    engine.dispose()
