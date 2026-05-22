"""FastAPI webhook router with endpoint security validation."""

import json
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.common.config import Config
from .validator import EndpointValidator
from .delivery import WebhookDelivery

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks")

# Shared instances (lazy-initialised to allow config injection)
_validator: Optional[EndpointValidator] = None
_delivery: Optional[WebhookDelivery] = None


def _get_validator() -> EndpointValidator:
    global _validator
    if _validator is None:
        _validator = EndpointValidator(Config())
    return _validator


def _get_delivery() -> WebhookDelivery:
    global _delivery
    if _delivery is None:
        _delivery = WebhookDelivery()
    return _delivery


# ── Request / Response models ───────────────────────────────────────


class RegisterWebhookRequest(BaseModel):
    """Request body for registering a new webhook endpoint."""

    url: str = Field(..., description="Target callback URL")
    max_retries: int = Field(default=3, ge=0, le=10, description="Max retry attempts")
    headers: Optional[dict[str, str]] = Field(default=None, description="Custom headers")


class RegisterWebhookResponse(BaseModel):
    """Response returned after successful webhook registration."""

    delivery_id: str
    status: str
    url: str
    validation: dict[str, Any]


class WebhookStatusResponse(BaseModel):
    """Response for webhook delivery status queries."""

    delivery_id: str
    url: str
    completed: bool
    attempts: list[dict[str, Any]]
    final_result: Optional[dict[str, Any]] = None


# ── API Endpoints ───────────────────────────────────────────────────


@router.post("/register", response_model=RegisterWebhookResponse)
async def register_webhook(request: RegisterWebhookRequest):
    """Register and validate a webhook endpoint.

    Validates the target URL against localhost / private IP restrictions
    **before** creating a delivery.  Returns a ``delivery_id`` that can
    be used to trigger and check delivery status.
    """
    validator = _get_validator()
    delivery = _get_delivery()

    # Validate the endpoint *before* persisting anything
    validation = validator.validate(request.url)
    if not validation.valid:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "webhook_validation_failed",
                "reason": validation.reason,
                "url": request.url,
            },
        )

    # Create the delivery (reserved but not yet started)
    delivery_id = delivery.create_delivery(
        url=request.url,
        payload={},  # placeholder; caller supplies payload via trigger
        headers=request.headers,
        max_retries=request.max_retries,
    )

    return RegisterWebhookResponse(
        delivery_id=delivery_id,
        status="registered",
        url=request.url,
        validation={
            "valid": validation.valid,
            "hostname": validation.hostname,
            "port": validation.port,
        },
    )


@router.post("/trigger/{delivery_id}")
async def trigger_webhook(
    delivery_id: str,
    request: Request,
):
    """Trigger delivery for a registered webhook.

    Accepts an arbitrary JSON payload that will be forwarded to the
    registered endpoint.  Performs the delivery synchronously (with
    retries) and returns the final result.
    """
    delivery = _get_delivery()

    state = delivery.get_state(delivery_id)
    if not state:
        raise HTTPException(status_code=404, detail=f"Delivery {delivery_id} not found")

    # Accept arbitrary JSON payload from the caller
    try:
        body = await request.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    # Override the placeholder payload
    state.payload = body

    result = await delivery.execute(delivery_id)

    return {
        "delivery_id": delivery_id,
        "success": result.success,
        "status_code": result.status_code,
        "error": result.error,
        "duration_ms": result.duration_ms,
        "attempts": len(state.attempts),
    }


@router.get("/status/{delivery_id}", response_model=WebhookStatusResponse)
async def webhook_status(delivery_id: str):
    """Query the current status of a webhook delivery."""
    delivery = _get_delivery()

    state = delivery.get_state(delivery_id)
    if not state:
        raise HTTPException(status_code=404, detail=f"Delivery {delivery_id} not found")

    return WebhookStatusResponse(
        delivery_id=state.delivery_id,
        url=state.url,
        completed=state.completed,
        attempts=[
            {
                "attempt": a.attempt,
                "success": a.success,
                "status_code": a.status_code,
                "error": a.error,
                "duration_ms": a.duration_ms,
            }
            for a in state.attempts
        ],
        final_result={
            "success": state.final_result.success,
            "status_code": state.final_result.status_code,
            "error": state.final_result.error,
            "duration_ms": state.final_result.duration_ms,
        }
        if state.final_result
        else None,
    )


@router.get("/validate-url")
async def validate_url(url: str = Query(..., description="Target URL to validate")):
    """Standalone URL validation endpoint.

    Returns validation results without creating a delivery.  Useful
    for pre-flight checks before registering a webhook.
    """
    validator = _get_validator()
    result = validator.validate(url)
    return {
        "valid": result.valid,
        "reason": result.reason,
        "hostname": result.hostname,
        "port": result.port,
    }