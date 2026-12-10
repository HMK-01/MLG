import io
from collections.abc import Generator
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import Base, get_db
from app.main import app
from app.models.core import User, UserRole, Workspace


@pytest.fixture()
def simple_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, dict[str, str], dict[str, str]], None, None]:
    """Provide authenticated ADMIN and VIEWER TestClients for Simple Mode & Admin tests."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    db_file = tmp_path / "test_simple.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    ws = Workspace(name="Simple Workspace", description="Diagnostic & Admin test")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    admin_user = User(
        email="simple_admin@example.com",
        full_name="Simple Admin",
        hashed_password=hash_password("AdminPass123!"),
        role=UserRole.ADMIN.value,
        workspace_id=ws.id,
    )
    viewer_user = User(
        email="simple_viewer@example.com",
        full_name="Simple Viewer",
        hashed_password=hash_password("ViewerPass123!"),
        role=UserRole.VIEWER.value,
        workspace_id=ws.id,
    )
    db.add_all([admin_user, viewer_user])
    db.commit()
    db.close()

    def override_get_db() -> Generator[Session, None, None]:
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        admin_tok = client.post(
            "/api/v1/auth/login",
            json={"email": "simple_admin@example.com", "password": "AdminPass123!"},
        ).json()["access_token"]
        viewer_tok = client.post(
            "/api/v1/auth/login",
            json={"email": "simple_viewer@example.com", "password": "ViewerPass123!"},
        ).json()["access_token"]

        yield (
            client,
            {"Authorization": f"Bearer {admin_tok}"},
            {"Authorization": f"Bearer {viewer_tok}"},
        )

    app.dependency_overrides.clear()
    get_settings.cache_clear()


def test_user_diagnostic_labeled_unlabeled_and_admin_cleanup(
    simple_client: tuple[TestClient, dict[str, str], dict[str, str]],
) -> None:
    client, admin_headers, viewer_headers = simple_client

    rng = np.random.default_rng(42)
    X_base = pd.DataFrame(
        {
            "age": rng.normal(35.0, 5.0, size=120),
            "spend": rng.normal(50.0, 10.0, size=120),
        }
    )
    y_base = ((X_base["age"] + X_base["spend"]) > 85.0).astype(int)

    clf = LogisticRegression()
    clf.fit(X_base, y_base)

    model_buf = io.BytesIO()
    joblib.dump(clf, model_buf)
    model_bytes = model_buf.getvalue()

    base_df = X_base.copy()
    base_df["churn"] = y_base
    base_csv = base_df.to_csv(index=False).encode("utf-8")

    X_new = pd.DataFrame(
        {
            "age": rng.normal(65.0, 5.0, size=120),
            "spend": rng.normal(120.0, 10.0, size=120),
        }
    )
    labeled_new_df = X_new.copy()
    labeled_new_df["churn"] = np.zeros(120, dtype=int)
    labeled_new_csv = labeled_new_df.to_csv(index=False).encode("utf-8")
    unlabeled_new_csv = X_new.to_csv(index=False).encode("utf-8")

    # 1. Regular VIEWER user can upload model + labeled shifted CSV
    resp_labeled = client.post(
        "/api/v1/simple/analyze",
        files={
            "baseline_file": ("base.csv", base_csv, "text/csv"),
            "new_file": ("new_labeled.csv", labeled_new_csv, "text/csv"),
            "model_file": ("clf.joblib", model_bytes, "application/octet-stream"),
        },
        headers=viewer_headers,
    )
    assert resp_labeled.status_code == 200
    body = resp_labeled.json()
    assert body["data_mode"] == "LABELED"
    assert body["model_class_name"] == "LogisticRegression"
    assert body["performance"]["dropped"] is True
    assert len(body["failing_rows"]) > 0
    assert len(body["model_recommendations"]) >= 1
    assert "age" in body["visual_distributions"]

    # 2. Regular VIEWER user can also analyze unlabeled shifted CSV
    resp_unlabeled = client.post(
        "/api/v1/simple/analyze",
        files={
            "baseline_file": ("base.csv", base_csv, "text/csv"),
            "new_file": ("new_unlabeled.csv", unlabeled_new_csv, "text/csv"),
            "model_file": ("clf.joblib", model_bytes, "application/octet-stream"),
        },
        headers=viewer_headers,
    )
    assert resp_unlabeled.status_code == 200
    assert resp_unlabeled.json()["data_mode"] == "UNLABELED"

    # 3. VIEWER cannot access Admin Control Center endpoints (403)
    assert client.get("/api/v1/admin/artifacts", headers=viewer_headers).status_code == 403

    # 4. ADMIN can inspect and delete uploaded artifacts
    art_list = client.get("/api/v1/admin/artifacts", headers=admin_headers)
    assert art_list.status_code == 200
    artifacts = art_list.json()
    assert len(artifacts) >= 3
    first_id = artifacts[0]["id"]
    del_resp = client.delete(f"/api/v1/admin/artifacts/{first_id}", headers=admin_headers)
    assert del_resp.status_code == 200