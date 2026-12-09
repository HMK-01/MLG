from fastapi import APIRouter

from app.api.v1 import auth, datasets, monitoring, schemas, simple, workspaces

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(auth.router)
api_router.include_router(workspaces.router)
api_router.include_router(schemas.router)
api_router.include_router(datasets.router)
api_router.include_router(monitoring.router)
api_router.include_router(simple.router)