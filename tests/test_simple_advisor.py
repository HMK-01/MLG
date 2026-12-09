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
    """Provide authenticated ADMIN and VIEWER TestClients for Simple Mode tests."""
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
    ws = Workspace(name="Simple Workspace", description="Simple mode test")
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


def test_simple_workflow_with_uploaded_model_and_viewer_guard(
    simple_client: tuple[TestClient, dict[str, str], dict[str, str]],
) -> None:
    client, admin_headers, viewer_headers = simple_client

    # Train a clean LogisticRegression classifier on baseline data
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

    # Shifted new dataset where relationship flips -> accuracy drops sharply
    X_new = pd.DataFrame(
        {
            "age": rng.normal(65.0, 5.0, size=120),
            "spend": rng.normal(120.0, 10.0, size=120),
        }
    )
    y_new = np.zeros(120, dtype=int)  # true labels flipped to 0 while model predicts 1
    new_df = X_new.copy()
    new_df["churn"] = y_new
    new_csv = new_df.to_csv(index=False).encode("utf-8")

    # 1. VIEWER cannot upload serialized model file (403)
    viewer_resp = client.post(
        "/api/v1/simple/analyze",
        files={
            "baseline_file": ("base.csv", base_csv, "text/csv"),
            "new_file": ("new.csv", new_csv, "text/csv"),
            "model_file": ("model.joblib", model_bytes, "application/octet-stream"),
        },
        headers=viewer_headers,
    )
    assert viewer_resp.status_code == 403

    # 2. VIEWER can run CSV-only simple analysis (200)
    viewer_csv_resp = client.post(
        "/api/v1/simple/analyze",
        files={
            "baseline_file": ("base.csv", base_csv, "text/csv"),
            "new_file": ("new.csv", new_csv, "text/csv"),
        },
        headers=viewer_headers,
    )
    assert viewer_csv_resp.status_code == 200
    assert viewer_csv_resp.json()["health_status"] == "ATTENTION_NEEDED"

    # 3. ADMIN uploads model + baseline + new CSV -> gets plain-English factors & tips
    admin_resp = client.post(
        "/api/v1/simple/analyze",
        files={
            "baseline_file": ("base.csv", base_csv, "text/csv"),
            "new_file": ("new.csv", new_csv, "text/csv"),
            "model_file": ("model.joblib", model_bytes, "application/octet-stream"),
        },
        headers=admin_headers,
    )
    assert admin_resp.status_code == 200
    body = admin_resp.json()
    assert body["health_status"] == "ATTENTION_NEEDED"
    assert body["model_used"] is True
    assert body["performance"]["dropped"] is True
    assert body["performance"]["delta_pct"] < -50.0
    assert len(body["changing_factors"]) >= 2
    assert len(body["improvement_suggestions"]) >= 1