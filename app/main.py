from fastapi import Depends, FastAPI
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.session import get_db

settings = get_settings()
logger = setup_logging(settings.log_level)

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Self-hosted ML reliability and monitoring platform",
)

app.include_router(api_router)


@app.get("/health", tags=["platform"])
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    """Check API and database connectivity."""
    db.execute(text("SELECT 1"))
    logger.info("Health check OK", extra={"extra_fields": {"endpoint": "/health"}})
    return {
        "status": "healthy",
        "app": settings.app_name,
        "environment": settings.app_env,
    }
