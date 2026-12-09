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
def perf_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, dict[str, str], int], None, None]:
    """Provide authenticated DATA_SCIENTIST TestClient and schema ID with prediction_id_column."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    db_file = tmp_path / "test_phase5.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    ws = Workspace(name="Perf Workspace", description="Phase 5 test workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    ds_user = User(
        email="perf_ds@example.com",
        full_name="Perf Analyst",
        hashed_password=hash_password("SecretPerf123!"),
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
            json={"email": "perf_ds@example.com", "password": "SecretPerf123!"},
        )
        headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

        schema_resp = client.post(
            "/api/v1/schemas",
            json={
                "workspace_id": ws_id,
                "name": "churn_scoring",
                "version": 1,
                "columns": {
                    "tenure": "numeric",
                    "pred_prob": "numeric",
                },
                "target_column": "churn",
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


def test_performance_degradation_and_root_cause_explainability(
    perf_client: tuple[TestClient, dict[str, str], int],
) -> None:
    client, headers, schema_id = perf_client

    # 1. Baseline reference batch with accurate predictions (F1 = 1.0)
    base_csv = (
        "pred_id,tenure,pred_prob,churn\n"
        "P1,24,0.92,1\n"
        "P2,36,0.88,1\n"
        "P3,5,0.10,0\n"
        "P4,8,0.15,0\n"
    ).encode("utf-8")
    base_resp = client.post(
        "/api/v1/datasets/upload",
        data={"schema_id": str(schema_id), "name": "base_scored", "dataset_role": "reference"},
        files={"file": ("base.csv", base_csv, "text/csv")},
        headers=headers,
    )
    assert base_resp.status_code == 201
    base_id = int(base_resp.json()["id"])

    # 2. Current batch with shifted tenure + degraded predictions (F1 drops to 0.0)
    curr_csv = (
        "pred_id,tenure,pred_prob,churn\n"
        "P101,80,0.12,1\n"
        "P102,90,0.18,1\n"
        "P103,95,0.89,0\n"
        "P104,100,0.91,0\n"
    ).encode("utf-8")
    curr_resp = client.post(
        "/api/v1/datasets/upload",
        data={"schema_id": str(schema_id), "name": "curr_degraded", "dataset_role": "current"},
        files={"file": ("curr.csv", curr_csv, "text/csv")},
        headers=headers,
    )
    assert curr_resp.status_code == 201
    curr_id = int(curr_resp.json()["id"])

    run_resp = client.post(
        "/api/v1/monitoring/runs",
        json={
            "baseline_dataset_id": base_id,
            "current_dataset_id": curr_id,
            "prediction_column": "pred_prob",
        },
        headers=headers,
    )
    assert run_resp.status_code == 201
    body = run_resp.json()
    assert body["overall_status"] == "CRITICAL"

    perf = body["results"]["performance"]
    assert perf["status"] == "CRITICAL"
    assert perf["baseline_metrics"]["f1"] == 1.0
    assert perf["current_metrics"]["f1"] == 0.0
    assert perf["f1_delta"] == -1.0

    explainability = body["results"]["explainability"]
    assert len(explainability["top_drivers"]) >= 1
    assert any("shadow retraining" in rec for rec in explainability["recommendations"])
