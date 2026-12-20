from typing import Annotated

from anyio import to_thread
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile

from app.api.accounts import Owner
from app.core.errors import ImageError
from app.core.photo import MAX_ZOOM, Framing
from app.ml.registry import Crop
from app.schemas import ApiError, Health, Prediction
from app.services.inference import InferenceService

router = APIRouter()


async def get_service(request: Request) -> InferenceService:
    return request.app.state.inference


Service = Annotated[InferenceService, Depends(get_service)]


@router.get("/health", tags=["System"])
async def health(service: Service) -> Health:
    """Ready once all checkpoints have loaded and passed their startup checks."""
    return Health(status="ready", models_loaded=1 + len(service.models.classifiers))


@router.get("/api/v1/crops", tags=["Classification"])
async def list_crops(service: Service) -> dict[Crop, tuple[str, ...]]:
    """List supported crops and their exact labels in training order."""
    return {crop: spec.labels for crop, spec in service.models.manifest.classifiers.items()}


@router.post(
    "/api/v1/predict",
    tags=["Classification"],
    responses={
        400: {"model": ApiError, "description": "Damaged image or malformed request"},
        413: {"model": ApiError, "description": "Upload or pixel limit exceeded"},
        415: {"model": ApiError, "description": "Unsupported image"},
    },
)
async def predict(
    request: Request,
    service: Service,
    owner: Owner,
    file: Annotated[UploadFile, File(description="One JPEG, PNG or WebP photo.")],
    crop: Annotated[Crop | None, Form(description="Omit to use automatic routing.")] = None,
    zoom: Annotated[
        float, Form(ge=1, le=MAX_ZOOM, description="Magnification. 1 uses the full image.")
    ] = 1.0,
    pan_x: Annotated[
        float, Form(ge=0, le=1, description="Horizontal crop position from left (0) to right (1).")
    ] = 0.5,
    pan_y: Annotated[
        float, Form(ge=0, le=1, description="Vertical crop position from top (0) to bottom (1).")
    ] = 0.5,
    top_k: Annotated[
        int, Query(ge=1, le=7, description="Total results including the best match.")
    ] = 3,
) -> Prediction:
    """Classify a leaf. Both stages return uncalibrated softmax scores.

    The classifier always chooses among known labels. A photo outside the supported
    crops may still receive a high score.
    """
    limit = request.app.state.settings.max_upload_bytes
    if file.size == 0:
        raise HTTPException(400, "The uploaded file is empty.")
    if file.size is not None and file.size > limit:
        raise HTTPException(413, f"Image exceeds {limit} bytes.")
    try:
        result = await to_thread.run_sync(
            service.predict,
            file.file,
            crop,
            top_k,
            owner is not None,
            Framing(zoom=zoom, pan_x=pan_x, pan_y=pan_y),
            limiter=request.app.state.limiter,
        )
        if owner is not None:
            await to_thread.run_sync(request.app.state.store.save, owner, result)
        return result
    except ImageError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
