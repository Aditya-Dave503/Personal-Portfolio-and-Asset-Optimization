import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import core.database as database
from core.database import Base, get_db
from main import app


@pytest.fixture(autouse=True)
def prevent_live_database_connections(monkeypatch):
    """Fail fast if any test attempts to open a session against the live Neon/external DB."""
    def _blocked_session_local(*args, **kwargs):
        raise RuntimeError(
            "Blocked access to live database in tests; use the isolated SQLite fixture."
        )

    monkeypatch.setattr(database, "SessionLocal", _blocked_session_local)


@pytest.fixture()
def isolated_db():
    """Provide an isolated, per-test in-memory SQLite session."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture()
def client(isolated_db):
    """FastAPI TestClient wired to the isolated in-memory SQLite session."""
    def _override_get_db():
        try:
            yield isolated_db
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.pop(get_db, None)
