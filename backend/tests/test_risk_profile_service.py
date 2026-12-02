from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.database import Base
from models import RiskProfile, User
import services.risk_profile_service as service
from schemas.risk_profile import RiskProfileCreate, RiskProfileUpdate


def get_profile_data():
    return RiskProfileCreate(
        max_loss_amount=50000,
        investment_horizon_years=10
    )


def test_create_risk_profile_success(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(
        service,
        "get_calculated_risk_score",
        lambda investment_horizon_years, max_loss_amount: 7
    )

    profile = service.create_risk_profile(db, 1, get_profile_data())

    assert profile.user_id == 1
    assert profile.max_loss_amount == 50000
    assert profile.investment_horizon_years == 10
    assert profile.calculated_risk_score == 7

    db.add.assert_called_once()
    db.commit.assert_called_once()
    db.refresh.assert_called_once_with(profile)


def test_invalid_user_id():
    db = MagicMock()

    with pytest.raises(service.RiskProfileValidationError):
        service.create_risk_profile(db, 0, get_profile_data())


def test_ml_scoring_failure(monkeypatch):
    db = MagicMock()

    def failing_ml(**kwargs):
        raise RuntimeError("ML model failed")

    monkeypatch.setattr(
        service,
        "get_calculated_risk_score",
        failing_ml
    )

    with pytest.raises(service.RiskScoringError):
        service.create_risk_profile(db, 1, get_profile_data())

    db.add.assert_not_called()


def test_invalid_ml_score(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(
        service,
        "get_calculated_risk_score",
        lambda **kwargs: 15
    )

    with pytest.raises(service.RiskScoringError):
        service.create_risk_profile(db, 1, get_profile_data())

    db.add.assert_not_called()


def test_database_failure_rolls_back(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(
        service,
        "get_calculated_risk_score",
        lambda **kwargs: 7
    )

    db.commit.side_effect = RuntimeError("Database failure")

    with pytest.raises(RuntimeError):
        service.create_risk_profile(db, 1, get_profile_data())

    db.rollback.assert_called_once()


def test_update_risk_profile_recalculates_score_and_preserves_single_record():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False)()

    try:
        user = User(email="rp_update@example.com", password_hash="hash")
        session.add(user)
        session.commit()
        session.refresh(user)

        created = service.create_risk_profile(
            session,
            user.id,
            RiskProfileCreate(
                max_loss_amount=5000,
                reference_investment_amount=100000,
                investment_horizon_years=2,
            ),
        )
        assert float(created.max_loss_percentage) == pytest.approx(5.0)
        initial_score = created.calculated_risk_score

        updated = service.update_risk_profile(
            session,
            user.id,
            RiskProfileUpdate(
                max_loss_percentage=35.0,
                reference_investment_amount=100000,
                investment_horizon_years=25,
            ),
        )
        assert updated.id == created.id
        assert float(updated.max_loss_amount) == pytest.approx(35000.0)
        assert float(updated.max_loss_percentage) == pytest.approx(35.0)
        assert updated.investment_horizon_years == 25
        assert updated.calculated_risk_score > initial_score
        assert session.query(RiskProfile).filter(RiskProfile.user_id == user.id).count() == 1
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_update_missing_risk_profile_raises():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False)()

    try:
        with pytest.raises(service.RiskProfileNotFoundError):
            service.update_risk_profile(
                session,
                999,
                RiskProfileUpdate(investment_horizon_years=10),
            )
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()
