"""Health and image analysis endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from backend.schemas.inference import AnalyzeResponse, HealthResponse
from backend.services.inference_service import (
    AnalysisOptionError,
    analyze_upload,
    health_payload,
)
from core.forensics.orchestrator import ForensicAnalysisError

router = APIRouter(tags=["inference"])

_ERROR_STATUS = {
    "not_found": status.HTTP_400_BAD_REQUEST,
    "unsupported_format": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    "invalid_image": status.HTTP_400_BAD_REQUEST,
    "preprocessing_error": status.HTTP_400_BAD_REQUEST,
    "model_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
    "not_supported": status.HTTP_501_NOT_IMPLEMENTED,
    "invalid_upload": status.HTTP_400_BAD_REQUEST,
    "invalid_options": status.HTTP_400_BAD_REQUEST,
}


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(**health_payload())


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    file: UploadFile = File(...),
    gradcam: bool = Query(True, description="Generate a real Grad-CAM artifact"),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    forensics: bool = Query(True, description="Include the Phase 3F forensic report"),
    include_regions: bool = Query(True, description="Include heuristic region review"),
    include_descriptors: bool = Query(
        True, description="Include deterministic frequency/spatial descriptors"
    ),
    include_uncertainty: bool = Query(
        True, description="Include non-calibrated review guidance"
    ),
    include_localization: bool = Query(
        False, description="Report explicit model-localization availability"
    ),
    include_robustness: bool = Query(
        False, description="Include an exploratory robustness transform preview"
    ),
    robustness_transform: Optional[str] = Query(
        None, description="Optional deterministic transform name"
    ),
    robustness_value: Optional[float] = Query(
        None, description="Optional parameter for the selected transform"
    ),
    robustness_seed: int = Query(0, ge=0, le=2**32 - 1),
    compare_transformed_prediction: bool = Query(
        False, description="Compare original and transformed predictions exploratorily"
    ),
) -> AnalyzeResponse:
    try:
        result = await analyze_upload(
            file,
            generate_gradcam=gradcam,
            threshold=threshold,
            forensics=forensics,
            include_regions=include_regions,
            include_descriptors=include_descriptors,
            include_uncertainty=include_uncertainty,
            include_localization=include_localization,
            include_robustness=include_robustness,
            robustness_transform=robustness_transform,
            robustness_value=robustness_value,
            robustness_seed=robustness_seed,
            compare_transformed_prediction=compare_transformed_prediction,
        )
    except AnalysisOptionError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_type": AnalysisOptionError.error_type,
                "error": str(exc),
            },
        ) from exc
    except ForensicAnalysisError as exc:
        raise HTTPException(
            status_code=_ERROR_STATUS.get(
                exc.error_type, status.HTTP_400_BAD_REQUEST
            ),
            detail={
                "error_type": exc.error_type,
                "error": str(exc),
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_type": "invalid_upload",
                "error": str(exc),
            },
        ) from exc

    if result.get("status") == "error":
        error_type = result.get("error_type", "inference_error")
        raise HTTPException(
            status_code=_ERROR_STATUS.get(
                error_type, status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail={
                "error_type": error_type,
                "error": result.get("error", "Inference failed"),
            },
        )

    # Auxiliary history only; persistence failures never affect this response.
    from backend.persistence import record_analysis

    record_analysis(kind="image", result=result)

    return AnalyzeResponse(**result)


__all__ = ["router"]
