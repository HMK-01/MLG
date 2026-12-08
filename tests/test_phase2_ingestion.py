from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import Base, get_db
from app.main import app
from app.models.core import User, UserRole, Workspace
from app.models.ingestion import Dataset


@pytest.fixture()
def ds_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, dict[str, str], int], None, None]:
    """Provide an authenticated DATA_SCIENTIST TestClient and workspace ID."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    db_file = tmp_path / "test_phase2.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    ws = Workspace(name="Churn Workspace", description="Phase 2 test workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    ds_user = User(
        email="ds@example.com",
        full_name="Data Scientist",
        hashed_password=hash_password("SecretDS123!"),
        role=UserRole.DATA_SCIENTIST.value,
        workspace_id=ws.id,
    )
    db.add(ds_user)
    db.commit()
    ws_id = ws.id
    db.close()

    def override_get_db() -> Session:  # type: ignore[misc]
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        login_resp = client.post(
            "/api/v1/auth/login",
            json={"email": "ds@example.com", "password": "SecretDS123!"},
        )
        token = login_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        yield client, headers, ws_id

    app.dependency_overrides.clear()
    get_settings.cache_clear()


def _register_churn_schema(client: TestClient, headers: dict[str, str], ws_id: int) -> int:
    resp = client.post(
        "/api/v1/schemas",
        json={
            "workspace_id": ws_id,
            "name": "customer_churn",
            "version": 1,
            "columns": {
                "tenure": "numeric",
                "monthly_charges": "numeric",
                "contract": "categorical",
            },
            "target_column": "churn",
            "id_column": "customer_id",
            "positive_class": "1",
        },
        headers=headers,
    )
    assert resp.status_code == 201
    return int(resp.json()["id"])


def test_valid_upload_profile_and_idempotency(
    ds_client: tuple[TestClient, dict[str, str], int],
) -> None:
    client, headers, ws_id = ds_client
    schema_id = _register_churn_schema(client, headers, ws_id)

    csv_content = (
        "customer_id,tenure,monthly_charges,contract,churn\n"
        "C1,12,50.0,Month-to-month,1\n"
        "C2,24,70.0,One year,0\n"
        "C3,,90.0,Two year,0\n"
        "C4,36,110.0,Month-to-month,1\n"
    ).encode("utf-8")

    # 1. Initial upload
    upload1 = client.post(
        "/api/v1/datasets/upload",
        data={"schema_id": str(schema_id), "name": "churn_baseline", "dataset_role": "reference"},
        files={"file": ("churn.csv", csv_content, "text/csv")},
        headers=headers,
    )
    assert upload1.status_code == 201
    body1 = upload1.json()
    assert body1["idempotent_hit"] is False
    assert body1["row_count"] == 4
    assert body1["column_count"] == 5

    profile = body1["profile"]
    assert profile["columns"]["tenure"]["missing_count"] == 1
    assert profile["columns"]["tenure"]["missing_pct"] == 25.0
    assert profile["columns"]["monthly_charges"]["stats"]["mean"] == 80.0
    assert profile["class_balance"]["counts"] == {"1": 2, "0": 2}

    # 2. Duplicate upload is idempotent (same ID, no extra DB row)
    upload2 = client.post(
        "/api/v1/datasets/upload",
        data={
            "schema_id": str(schema_id),
            "name": "churn_baseline_dup",
            "dataset_role": "reference",
        },
        files={"file": ("churn.csv", csv_content, "text/csv")},
        headers=headers,
    )

    assert upload2.status_code == 201
    body2 = upload2.json()
    assert body2["id"] == body1["id"]
    assert body2["idempotent_hit"] is True

    # 3. Profile is retrievable via GET /datasets/{id}
    fetched = client.get(f"/api/v1/datasets/{body1['id']}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["row_count"] == 4

    override_fn = app.dependency_overrides[get_db]
    db = next(override_fn())
    count = db.scalar(select(func.count()).select_from(Dataset))
    assert count == 1
    db.close()


def test_reject_wrong_file_type_and_schema_mismatch(
    ds_client: tuple[TestClient, dict[str, str], int],
) -> None:
    client, headers, ws_id = ds_client
    schema_id = _register_churn_schema(client, headers, ws_id)

    # 1. Non-CSV file rejected
    bad_type = client.post(
        "/api/v1/datasets/upload",
        data={"schema_id": str(schema_id), "name": "notes"},
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        headers=headers,
    )
    assert bad_type.status_code == 422
    assert bad_type.json()["detail"]["code"] == "INVALID_FILE_TYPE"

    # 2. Missing column returns structured SCHEMA_MISMATCH
    missing_col_csv = b"customer_id,tenure,contract,churn\nC1,12,Month-to-month,1\n"
    mismatch = client.post(
        "/api/v1/datasets/upload",
        data={"schema_id": str(schema_id), "name": "missing_col"},
        files={"file": ("bad.csv", missing_col_csv, "text/csv")},
        headers=headers,
    )
    assert mismatch.status_code == 422
    detail = mismatch.json()["detail"]
    assert detail["code"] == "SCHEMA_MISMATCH"
    assert "monthly_charges" in detail["errors"][0]["missing_columns"]

    # 3. Non-numeric value in numeric column returns COLUMN_TYPE_MISMATCH
    bad_numeric_csv = (
        b"customer_id,tenure,monthly_charges,contract,churn\n"
        b"C1,not_a_number,50.0,Month-to-month,1\n"
    )
    bad_num_resp = client.post(
        "/api/v1/datasets/upload",
        data={"schema_id": str(schema_id), "name": "bad_num"},
        files={"file": ("bad_num.csv", bad_numeric_csv, "text/csv")},
        headers=headers,
    )
    assert bad_num_resp.status_code == 422
    assert bad_num_resp.json()["detail"]["code"] == "COLUMN_TYPE_MISMATCH"
