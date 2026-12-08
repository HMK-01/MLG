from pathlib import Path

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session, sessionmaker

from alembic import command
from app.core.security import hash_password
from app.db.session import Base, get_db
from app.main import app
from app.models.core import AuditLog, User, UserRole, Workspace


def test_alembic_migration_on_empty_db(tmp_path: Path) -> None:
    """Verify Alembic migrations build all Phase 1 tables on an empty SQLite DB."""
    db_file = tmp_path / "fresh_migration.db"
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file}")

    command.upgrade(alembic_cfg, "head")

    engine = create_engine(f"sqlite:///{db_file}")
    tables = set(inspect(engine).get_table_names())
    assert {"workspaces", "users", "audit_log", "alembic_version"}.issubset(tables)


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Provide a FastAPI TestClient wired to an isolated temporary SQLite database."""
    db_file = tmp_path / "test_phase1.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    ws = Workspace(name="Test Workspace", description="Isolated test workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    admin = User(
        email="admin@example.com",
        full_name="Test Admin",
        hashed_password=hash_password("SecretAdmin123!"),
        role=UserRole.ADMIN.value,
        workspace_id=ws.id,
    )
    viewer = User(
        email="viewer@example.com",
        full_name="Test Viewer",
        hashed_password=hash_password("SecretViewer123!"),
        role=UserRole.VIEWER.value,
        workspace_id=ws.id,
    )
    db.add_all([admin, viewer])
    db.commit()
    db.close()

    def override_get_db() -> Session:  # type: ignore[misc]
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_password_not_stored_plaintext(tmp_path: Path) -> None:
    raw_pw = "PlainPassword999!"
    hashed = hash_password(raw_pw)
    assert hashed != raw_pw
    assert raw_pw not in hashed


def test_login_and_rbac_enforcement(client: TestClient) -> None:
    # 1. Invalid password fails with 401
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    # 2. ADMIN login succeeds and accesses admin route + workspace creation
    admin_login = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@example.com", "password": "SecretAdmin123!"},
    )
    assert admin_login.status_code == 200
    admin_token = admin_login.json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    admin_check = client.get("/api/v1/auth/admin-check", headers=admin_headers)
    assert admin_check.status_code == 200
    assert admin_check.json()["admin_email"] == "admin@example.com"

    ws_create = client.post(
        "/api/v1/workspaces",
        json={"name": "Fraud Detection", "description": "Card fraud models"},
        headers=admin_headers,
    )
    assert ws_create.status_code == 201

    # 3. VIEWER login succeeds, can list workspaces, but is blocked (403) from admin routes
    viewer_login = client.post(
        "/api/v1/auth/login",
        json={"email": "viewer@example.com", "password": "SecretViewer123!"},
    )
    assert viewer_login.status_code == 200
    viewer_headers = {"Authorization": f"Bearer {viewer_login.json()['access_token']}"}

    viewer_ws_list = client.get("/api/v1/workspaces", headers=viewer_headers)
    assert viewer_ws_list.status_code == 200
    assert len(viewer_ws_list.json()) >= 2

    viewer_admin_check = client.get("/api/v1/auth/admin-check", headers=viewer_headers)
    assert viewer_admin_check.status_code == 403

    viewer_ws_create = client.post(
        "/api/v1/workspaces",
        json={"name": "Unauthorized WS"},
        headers=viewer_headers,
    )
    assert viewer_ws_create.status_code == 403


def test_audit_log_records_login(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@example.com", "password": "SecretAdmin123!"},
    )
    assert resp.status_code == 200

    # Query via overridden DB session
    override_fn = app.dependency_overrides[get_db]
    db_gen = override_fn()
    db: Session = next(db_gen)
    logs = db.scalars(select(AuditLog).where(AuditLog.action == "USER_LOGIN")).all()
    assert len(logs) >= 1
    db.close()
