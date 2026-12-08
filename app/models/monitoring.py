from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MonitoringRun(Base):
    __tablename__ = "monitoring_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    workspace_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("workspaces.id"), nullable=False, index=True
    )
    schema_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("schemas.id"), nullable=False, index=True
    )
    baseline_dataset_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("datasets.id"), nullable=False, index=True
    )
    current_dataset_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("datasets.id"), nullable=False, index=True
    )
    overall_status: Mapped[str] = mapped_column(String(20), nullable=False)  # OK, WARN, CRITICAL
    drifted_feature_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_feature_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    results_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
