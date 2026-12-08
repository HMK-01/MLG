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
def sim_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, dict[str, str], int], None, None]:
    """Provide an authenticated ML_ENGINEER TestClient and schema ID."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    db_file = tmp_path / "test_phase3.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    ws = Workspace(name="Simulator Workspace", description="Phase 3 test workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    eng_user = User(
        email="mleng@example.com",
        full_name="ML Engineer",
        hashed_password=hash_password("SecretEng123!"),
        role=UserRole.ML_ENGINEER.value,
        workspace_id=ws.id,
    )
    db.add(eng_user)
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
            json={"email": "mleng@example.com", "password": "SecretEng123!"},
        )
        headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

        schema_resp = client.post(
            "/api/v1/schemas",
            json={
                "workspace_id": ws_id,
                "name": "fraud_tx",
                "version": 1,
                "columns": {
                    "amount": "numeric",
                    "merchant_category": "categorical",
                    "is_international": "boolean",
                },
                "target_column": "is_fraud",
                "id_column": "tx_id",
                "prediction_id_column": "pred_id",
                "positive_class": "1",
            },
            headers=headers,
        )
        assert schema_resp.status_code == 201
        schema_id = int(schema_resp.json()["id"])

        yield client, headers, schema_id

    app.dependency_overrides.clear()
    get_settings.cache_clear()


def test_deterministic_reproducibility_and_idempotency(
    sim_client: tuple[TestClient, dict[str, str], int],
) -> None:
    client, headers, schema_id = sim_client

    payload = {
        "schema_id": schema_id,
        "name": "clean_ref_batch",
        "dataset_role": "reference",
        "row_count": 300,
        "scenario": "clean",
        "severity": 0.0,
        "random_seed": 123,
    }
    resp1 = client.post("/api/v1/datasets/simulate", json=payload, headers=headers)
    assert resp1.status_code == 201
    body1 = resp1.json()
    assert body1["idempotent_hit"] is False
    assert body1["row_count"] == 300
    assert body1["column_count"] == 6

    # Same seed and config yields identical SHA-256 and reuses dataset ID
    resp2 = client.post("/api/v1/datasets/simulate", json=payload, headers=headers)
    assert resp2.status_code == 201
    body2 = resp2.json()
    assert body2["sha256"] == body1["sha256"]
    assert body2["id"] == body1["id"]
    assert body2["idempotent_hit"] is True


def test_covariate_missingness_and_label_drift_scenarios(
    sim_client: tuple[TestClient, dict[str, str], int],
) -> None:
    client, headers, schema_id = sim_client

    # 1. Clean baseline
    clean_resp = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "baseline_clean",
            "dataset_role": "reference",
            "row_count": 500,
            "scenario": "clean",
            "severity": 0.0,
            "random_seed": 7,
        },
        headers=headers,
    )
    assert clean_resp.status_code == 201
    clean_body = clean_resp.json()
    clean_mean = clean_body["profile"]["columns"]["amount"]["stats"]["mean"]
    clean_pos_rate = clean_body["profile"]["class_balance"]["proportions"]["1"]

    # 2. Covariate shift increases numeric mean substantially
    shift_resp = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "shifted_batch",
            "baseline_dataset_id": clean_body["id"],
            "row_count": 500,
            "scenario": "covariate_shift",
            "severity": 0.8,
            "random_seed": 8,
        },
        headers=headers,
    )
    assert shift_resp.status_code == 201
    shifted_mean = shift_resp.json()["profile"]["columns"]["amount"]["stats"]["mean"]
    assert shifted_mean > clean_mean + 15.0

    # 3. Missingness spike injects elevated NaN percentage
    miss_resp = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "missing_batch",
            "baseline_dataset_id": clean_body["id"],
            "row_count": 500,
            "scenario": "missingness_spike",
            "severity": 0.7,
            "random_seed": 9,
        },
        headers=headers,
    )
    assert miss_resp.status_code == 201
    miss_pct = miss_resp.json()["profile"]["columns"]["amount"]["missing_pct"]
    assert miss_pct > 30.0

    # 4. Label drift shifts positive target rate upward
    label_resp = client.post(
        "/api/v1/datasets/simulate",
        json={
            "schema_id": schema_id,
            "name": "label_drift_batch",
            "baseline_dataset_id": clean_body["id"],
            "row_count": 500,
            "scenario": "label_drift",
            "severity": 0.9,
            "random_seed": 10,
        },
        headers=headers,
    )
    assert label_resp.status_code == 201
    drifted_pos_rate = label_resp.json()["profile"]["class_balance"]["proportions"]["1"]
    assert drifted_pos_rate > clean_pos_rate + 0.25
