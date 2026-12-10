import hashlib
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.audit import record_audit_event
from app.core.config import get_settings
from app.db.session import get_db
from app.models.artifacts import UploadedArtifact
from app.models.core import User
from app.services.simple_advisor import run_simple_analysis

router = APIRouter(prefix="/simple", tags=["simple"])


class SimpleAnalyzeResponse(BaseModel):
    health_status: str
    headline: str
    data_mode: str
    data_mode_description: str
    model_class_name: str | None
    baseline_rows: int
    current_rows: int
    target_column: str | None
    model_used: bool
    performance: dict[str, Any] | None
    changing_factors: list[dict[str, Any]]
    failing_rows: list[dict[str, Any]]
    improvement_suggestions: list[str]
    model_recommendations: list[dict[str, str]]
    visual_distributions: dict[str, dict[str, Any]]
    technical_details: dict[str, Any]


def _persist_artifact(
    db: Session,
    actor: User,
    artifact_type: str,
    original_filename: str,
    raw_bytes: bytes,
    model_class_name: str | None = None,
) -> None:
    """Save uploaded file to disk and record metadata for Admin governance."""
    settings = get_settings()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    target_dir = Path(settings.data_dir) / "artifacts" / artifact_type
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_suffix = Path(original_filename).suffix or ".bin"
    dest_path = target_dir / f"{digest[:16]}{safe_suffix}"
    if not dest_path.exists():
        dest_path.write_bytes(raw_bytes)

    record = UploadedArtifact(
        workspace_id=actor.workspace_id,
        uploaded_by_user_id=actor.id,
        artifact_type=artifact_type,
        original_filename=original_filename,
        model_class_name=model_class_name,
        storage_path=str(dest_path),
        sha256=digest,
        size_bytes=len(raw_bytes),
    )
    db.add(record)
    db.commit()


@router.post("/analyze", response_model=SimpleAnalyzeResponse)
async def analyze_simple_workflow(
    baseline_file: UploadFile = File(...),
    new_file: UploadFile = File(...),
    model_file: UploadFile | None = File(None),
    target_column: str | None = Form(None),
    db: Session = Depends(get_db),
    actor: User = Depends(get_current_user),
) -> SimpleAnalyzeResponse:
    """Beginner-friendly diagnostic analysis available to all authenticated users."""
    baseline_bytes = await baseline_file.read()
    new_bytes = await new_file.read()
    model_bytes = await model_file.read() if model_file is not None else None

    try:
        report = run_simple_analysis(
            baseline_bytes=baseline_bytes,
            current_bytes=new_bytes,
            model_bytes=model_bytes,
            target_column=target_column,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    _persist_artifact(
        db=db,
        actor=actor,
        artifact_type="baseline_csv",
        original_filename=baseline_file.filename or "baseline.csv",
        raw_bytes=baseline_bytes,
    )
    _persist_artifact(
        db=db,
        actor=actor,
        artifact_type="shifted_csv",
        original_filename=new_file.filename or "shifted.csv",
        raw_bytes=new_bytes,
    )
    if model_bytes is not None and model_file is not None:
        _persist_artifact(
            db=db,
            actor=actor,
            artifact_type="model",
            original_filename=model_file.filename or "model.joblib",
            raw_bytes=model_bytes,
            model_class_name=report.get("model_class_name"),
        )

    record_audit_event(
        db=db,
        action="SIMPLE_ANALYSIS_COMPLETED",
        resource_type="simple_analysis",
        resource_id=baseline_file.filename or "baseline.csv",
        actor=actor,
        details={
            "health_status": report["health_status"],
            "data_mode": report["data_mode"],
            "model_used": report["model_used"],
            "model_class": report.get("model_class_name"),
        },
    )
    return SimpleAnalyzeResponse(**report)