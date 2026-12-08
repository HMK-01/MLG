from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import Base, get_db
from app.main import app
from app.models.core import User, UserRole, Workspace


@pytest.fixture()
def drift_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, dict[str, str], int, int], None, None]:
    """Provide authenticated DATA_SCIENTIST TestClient, schema ID, and baseline dataset ID."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    db_file = tmp_path / "test_phase4.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    ws = Workspace(name="Drift Workspace", description="Phase 4 test workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    ds_user = User(
        email="drift_ds@example.com",
        full_name="Drift Analyst",
        hashed_password=hash_password("SecretDrift123!"),
        role=UserRole.DATA_SCIENTIST.value,
        workspace_id=ws.id,
    )
    db.add(ds_user)
    db.commit()
    ws_id = ws.id
    db.close()

    def override_get_db() -> Generator[Session, None, None]:
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        login_resp = client.post(
            "/api/v1/auth/login",
            json={"email": "drift_ds@example.com", "password": "SecretDrift123!"},
        )
        headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

        schema_resp = client.post(
            "/api/v1/schemas",
            json={
                "workspace_id": ws_id,
                "name": "credit_risk",
                "version": 1,
                "columns": {
                    "income": "numeric",
                    "region": "categorical",
                    "has_collateral": "boolean",
                },
                "target_column": "defaulted",
                "id_column": "loan_id",
                "positive_class": "1",
            },
            headers=headers,
        )
        assert schema_resp.status_code == 201
        schema_id = int(schema_resp.json()["id"])

        base_resp = client.post(
            "/api/v1/datasets/simulate",
            json={
                "schema_id": schema_id,
                "name": "baseline_reference",
                "dataset_role": "reference",
                "row_count": 600,
                "scenario": "clean",
                "severity": 0.0,
                "random_seed": 100,
            },
            headers=headers,
        )
        assert base_resp.status_code == 201
        baseline_id = int(base_resp.json()["id"])

        yield client, headers, schema_id, baseline_id

    app.dependency_overrides.clear()
    get_settings.cache_clear()


def test_clean_batch_returns_ok_status(
    drift_client: tuple[TestClient, dict[str, str], int, int],
) -> None:
    client, headers, schema_id, baseline_id = drift_client

    curr_resp = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "clean_prod_batch",
            "baseline_dataset_id": baseline_id,
            "row_count": 600,
            "scenario": "clean",
            "severity": 0.0,
            "random_seed": 200,
        },
        headers=headers,
    )
    assert curr_resp.status_code == 201
    curr_id = int(curr_resp.json()["id"])

    run_resp = client.post(
        "/api/v1/monitoring/runs",
        json={"baseline_dataset_id": baseline_id, "current_dataset_id": curr_id},
        headers=headers,
    )
    assert run_resp.status_code == 201
    body = run_resp.json()
    assert body["overall_status"] == "OK"
    assert body["drifted_feature_count"] == 0
    assert body["results"]["features"]["income"]["psi"] < 0.10
    assert body["results"]["features"]["region"]["js_divergence"] < 0.10


def test_detects_covariate_missingness_and_label_drift(
    drift_client: tuple[TestClient, dict[str, str], int, int],
) -> None:
    client, headers, schema_id, baseline_id = drift_client

    # 1. Covariate shift triggers CRITICAL PSI/KS/JS
    shift_ds = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "shifted_prod",
            "baseline_dataset_id": baseline_id,
            "row_count": 600,
            "scenario": "covariate_shift",
            "severity": 0.9,
            "random_seed": 301,
        },
        headers=headers,
    ).json()

    shift_run = client.post(
        "/api/v1/monitoring/runs",
        json={"baseline_dataset_id": baseline_id, "current_dataset_id": shift_ds["id"]},
        headers=headers,
    )
    assert shift_run.status_code == 201
    shift_body = shift_run.json()
    assert shift_body["overall_status"] == "CRITICAL"
    assert shift_body["drifted_feature_count"] >= 2
    assert shift_body["results"]["features"]["income"]["psi"] >= 0.25
    assert shift_body["results"]["features"]["region"]["js_divergence"] >= 0.20

    # 2. Missingness spike triggers CRITICAL quality alert
    miss_ds = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "missing_prod",
            "baseline_dataset_id": baseline_id,
            "row_count": 600,
            "scenario": "missingness_spike",
            "severity": 0.8,
            "random_seed": 302,
        },
        headers=headers,
    ).json()

    miss_run = client.post(
        "/api/v1/monitoring/runs",
        json={"baseline_dataset_id": baseline_id, "current_dataset_id": miss_ds["id"]},
        headers=headers,
    )
    assert miss_run.status_code == 201
    miss_body = miss_run.json()
    assert miss_body["overall_status"] == "CRITICAL"
    assert miss_body["results"]["features"]["income"]["quality_status"] == "CRITICAL"
    assert miss_body["results"]["features"]["income"]["missing_delta_pct"] >= 15.0

    # 3. Label drift triggers target_drift alert
    label_ds = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "label_drift_prod",
            "baseline_dataset_id": baseline_id,
            "row_count": 600,
            "scenario": "label_drift",
            "severity": 0.9,
            "random_seed": 303,
        },
        headers=headers,
    ).json()

    label_run = client.post(
        "/api/v1/monitoring/runs",
        json={"baseline_dataset_id": baseline_id, "current_dataset_id": label_ds["id"]},
        headers=headers,
    )
    assert label_run.status_code == 201
    label_body = label_run.json()
    assert label_body["overall_status"] == "CRITICAL"
    assert label_body["results"]["target_drift"]["status"] == "CRITICAL"

    # 4. List runs endpoint returns all persisted runs
    list_resp = client.get("/api/v1/monitoring/runs", headers=headers)
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 3
