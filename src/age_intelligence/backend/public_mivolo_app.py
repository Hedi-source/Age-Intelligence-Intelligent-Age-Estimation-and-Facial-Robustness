"""Interactive public-serving API; historical application factory is unchanged."""
import logging
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from python_multipart.exceptions import MultipartParseError
from age_intelligence.backend.app import create_app
from age_intelligence.backend.service import BackendSettings, ImageRequestError
from age_intelligence.backend.public_mivolo_service import PublicMivoloInferenceService


def create_public_app(settings=None, service_factory=PublicMivoloInferenceService):
    settings = settings or BackendSettings()
    app = create_app(settings, service_factory)

    @app.post('/api/v1/select-face')
    async def select_face(request: Request):
        try:
            async with request.form(max_files=1, max_fields=1, max_part_size=settings.max_upload_bytes) as form:
                entries = list(form.multi_items())
                if (len(entries) != 2 or sorted(k for k, _ in entries) != ['face_id', 'image'] or
                        not isinstance(form.get('image'), UploadFile) or
                        not isinstance(form.get('face_id'), str) or len(form['face_id']) != 64 or
                        any(c not in '0123456789abcdef' for c in form['face_id'])):
                    return JSONResponse({'detail': 'Send one image and one valid face_id.'}, status_code=400)
                data = await form['image'].read(settings.max_upload_bytes + 1)
                face_id = form['face_id']
            return JSONResponse(await run_in_threadpool(request.app.state.service.predict_bytes, data, face_id))
        except ImageRequestError as exc:
            return JSONResponse({'detail': str(exc)}, status_code=exc.status_code)
        except (HTTPException, MultipartParseError):
            return JSONResponse({'detail': 'Invalid face selection request.'}, status_code=400)
        except Exception:
            logging.getLogger(__name__).exception('Selected-face prediction failed')
            return JSONResponse({'detail': 'Prediction failed; check the local server log.'}, status_code=500)

    return app
