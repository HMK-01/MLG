import json
from typing import Any

from sqlalchemy.orm import Session

from app.models.core import AuditLog, User


def record_audit_event(
    db: Session,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    actor: User | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    """Persist an audit log entry for a sensitive action."""
    entry = AuditLog(
        actor_user_id=actor.id if actor else None,
        actor_email=actor.email if actor else None,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details=json.dumps(details, default=str) if details else None,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
