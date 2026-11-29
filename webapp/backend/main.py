from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from core import config, ml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import predict


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the models at startup, so a missing or incompatible model file stops the deployment."""
    ml.load_models()
    yield


app = FastAPI(
    title="Authorship Verification DT - backend",
    description="API for verifying if two texts are written by the same author",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
)

# included routers
app.include_router(predict.router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": app.title, "version": app.version, "docs": "/docs"}


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}
