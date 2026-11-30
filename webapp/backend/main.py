from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from core import config, ml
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


@app.exception_handler(RequestValidationError)
async def request_validation_error(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    """Answer a request the schema refuses without sending the submitted texts back."""
    errors = []
    for item in error.errors():
        # "input" and "ctx" are left out, they repeat the submitted text
        errors.append({"type": item["type"], "loc": item["loc"], "msg": item["msg"]})
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": errors},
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
