from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import models  # noqa: F401  (register tables)
from .config import get_settings
from .db import Base, engine
from .routers import auth, families, invites, voice
from .voice import get_embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    # MVP: create tables directly. Move to Alembic migrations before the schema needs to evolve.
    Base.metadata.create_all(engine)
    get_embedder()  # load the model at boot, not on the first request
    yield


app = FastAPI(title="Kinvox API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
for r in (auth.router, families.router, invites.router, voice.router):
    app.include_router(r)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "model": get_embedder().name, "threshold": get_settings().match_threshold}
