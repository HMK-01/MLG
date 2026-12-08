from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SchemaDefinition(Base):
    __tablename__ = "schemas"
    __table_args__ = (
        UniqueConstraint("workspace_id", "name", "version", name="uq_schema_ws_name_ver"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    workspace_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("workspaces.id"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    columns_json: Mapped[str] = mapped_column(Text, nullable=False)
    target_column: Mapped[str | None] = mapped_column(String(120), nullable=True)
    id_column: Mapped[str | None] = mapped_column(String(120), nullable=True)
    prediction_id_column: Mapped[str | None] = mapped_column(String(120), nullable=True)
    positive_class: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_by: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (
        UniqueConstraint("workspace_id", "schema_id", "sha256", name="uq_dataset_ws_schema_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    workspace_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("workspaces.id"), nullable=False, index=True
    )
    schema_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("schemas.id"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(180), nullable=False)
    dataset_role: Mapped[str] = mapped_column(String(40), default="reference", nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    profile_json: Mapped[str] = mapped_column(Text, nullable=False)
    uploaded_by: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
