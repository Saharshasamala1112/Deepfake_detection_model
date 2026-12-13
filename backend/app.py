"""Minimal FastAPI application for the Phase 0 image baseline."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.routes.history import router as history_router
from backend.routes.inference import router as inference_router
from backend.routes.video import router as video_router
from core.config import get_settings

settings = get_settings()
app = FastAPI(
    title="IndicDeepGuard Phase 0 API",
    version="0.1.0",
    description="Model-based image deepfake detection baseline. No authentication is implemented.",
)

default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
configured_origins = os.environ.get("INDICDEEPGUARD_CORS_ORIGINS")
origins = (
    [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
    if configured_origins
    else default_origins
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

settings.output_dir.mkdir(parents=True, exist_ok=True)
app.mount("/artifacts", StaticFiles(directory=str(settings.output_dir)), name="artifacts")
app.include_router(inference_router)
app.include_router(video_router)
app.include_router(history_router)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, dict) else {"error": str(exc.detail)}
    body = {
        "status": "error",
        "type": "api",
        "error_type": detail.get("error_type", "http_error"),
        "error": detail.get("error", str(exc.detail)),
    }
    return JSONResponse(status_code=exc.status_code, content=body)


__all__ = ["app"]
