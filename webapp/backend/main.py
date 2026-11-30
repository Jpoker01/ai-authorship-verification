from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import RequestResponseEndpoint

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


# Registered before the CORS middleware, so the 413 also carries the CORS header
@app.middleware("http")
async def refuse_large_body(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    """Answer 413 when the declared body size is over the limit, before the body is read."""
    # A body sent in chunks declares no size and is not caught here
    content_length = request.headers.get("content-length")
    if content_length is not None and int(content_length) > config.MAX_BODY_BYTES:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={"detail": "The request body is too large."},
        )
    return await call_next(request)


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
