"""FastAPI factory; importing this module never loads a model or any dataset."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from python_multipart.exceptions import MultipartParseError

from age_intelligence.backend.service import BackendSettings, ImageRequestError, InferenceService

logger = logging.getLogger(__name__)


class BoundedBodyMiddleware:
    """Bound the complete multipart body before parsing/spooling an upload."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        chunks = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                response = JSONResponse({"detail": "Request exceeds the upload size limit."},
                                        status_code=413, headers={"Cache-Control": "no-store"})
                return await response(scope, receive, send)
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def no_store(message):
            if message["type"] == "http.response.start":
                message["headers"] = list(message.get("headers", [])) + [(b"cache-control", b"no-store")]
            await send(message)

        await self.app(scope, replay, no_store)


def create_app(settings: BackendSettings | None = None,
               service_factory: Callable = InferenceService) -> FastAPI:
    settings = settings or BackendSettings()

    @asynccontextmanager
    async def lifespan(app):
        # Failure is intentional: do not serve a silently uncalibrated model.
        app.state.service = await run_in_threadpool(service_factory, settings)
        yield
        app.state.service = None

    app = FastAPI(title="Facial Age Estimation", version="1.0.0", lifespan=lifespan)
    app.add_middleware(BoundedBodyMiddleware, max_bytes=settings.max_upload_bytes + 65536)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins),
                       allow_credentials=False, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    @app.get("/health")
    async def health(request: Request):
        return {"status": "ready", "calibration_loaded": True}

    @app.get("/api/v1/model-info")
    async def model_info(request: Request):
        return request.app.state.service.model_info()

    @app.post("/api/v1/predict", openapi_extra={"requestBody": {
        "required": True, "content": {"multipart/form-data": {"schema": {
            "type": "object", "required": ["image"], "properties": {
                "image": {"type": "string", "format": "binary"}}}}}}})
    async def predict(request: Request):
        try:
            async with request.form(max_files=1, max_fields=0,
                                    max_part_size=settings.max_upload_bytes) as form:
                entries = list(form.multi_items())
                if len(entries) != 1 or entries[0][0] != "image" or not isinstance(entries[0][1], UploadFile):
                    return JSONResponse({"detail": "Send exactly one image file in the 'image' field."}, status_code=400)
                data = await entries[0][1].read(settings.max_upload_bytes + 1)
            result = await run_in_threadpool(request.app.state.service.predict_bytes, data)
            return JSONResponse(result)
        except ImageRequestError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)
        except (HTTPException, MultipartParseError) as exc:
            return JSONResponse({"detail": "Invalid multipart request; send exactly one image file."}, status_code=400)
        except Exception:
            # Do not disclose local paths or uploaded filenames in responses.
            logger.exception("Image prediction failed")
            return JSONResponse({"detail": "Prediction failed; check the local server log."}, status_code=500)

    return app
