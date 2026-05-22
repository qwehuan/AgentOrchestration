"""Shared API service layer — input validation and access control guards.

All read/mutation operations must go through this layer so that guards
are enforced *before* any data lookup or mutation is attempted.
"""

from typing import Any, Dict, List, Optional, Set

from fastapi import HTTPException
from src.agent.registry import AgentRegistry

# Fields that are only visible to admin users.
# Non-admin requests asking for these fields explicitly, or endpoints
# that return them by default, must be rejected before data access.
ADMIN_ONLY_FIELDS: Set[str] = {
    "config",
    "api_key",
    "internal_metadata",
    "secrets",
}

# Default public fields returned for non-admin run detail responses.
PUBLIC_RUN_FIELDS: Set[str] = {
    "id",
    "agent_id",
    "agent_name",
    "agent_type",
    "status",
    "created_at",
    "updated_at",
    "version",
}


def validate_admin_fields_access(
    requested_fields: Optional[List[str]],
    user_role: str,
) -> None:
    """Guard that rejects requests for admin-only fields by non-admin users.

    Must be called *before* any data lookup or mutation so that
    protected data is never touched for unauthorized requests.

    Raises HTTPException 403 if a non-admin requests admin-only fields.
    """
    if user_role == "admin":
        return  # admins can request any field

    # If no specific fields are requested, the endpoint returns
    # public fields only — that's fine for non-admins.
    if not requested_fields:
        return

    requested = set(requested_fields)
    forbidden = requested & ADMIN_ONLY_FIELDS
    if forbidden:
        raise HTTPException(
            status_code=403,
            detail=f"Access denied: admin-only fields not permitted: {', '.join(sorted(forbidden))}",
        )


def filter_admin_fields(
    data: Dict[str, Any],
    user_role: str,
) -> Dict[str, Any]:
    """Remove admin-only fields from a response dict for non-admin users.

    Should be called *after* validate_admin_fields_access has already
    been enforced (or as a second layer of defense).
    """
    if user_role == "admin":
        return data
    return {k: v for k, v in data.items() if k not in ADMIN_ONLY_FIELDS}


class RunService:
    """Service layer for run detail operations with built-in field guards."""

    def __init__(self, registry: Optional[AgentRegistry] = None):
        self._registry = registry or AgentRegistry()

    def get_run_detail(
        self,
        agent_id: str,
        user_role: str,
        fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Fetch run detail, enforcing admin-only field access *before*
        any data lookup."""

        # --- GUARD: validate field access before any data operation ---
        validate_admin_fields_access(fields, user_role)

        # --- DATA LOOKUP (only reached if guard passes) ---
        agent = self._registry.get(agent_id)
        if not agent:
            raise HTTPException(status_code=404, detail="Run not found")

        result = dict(agent)

        # If specific fields were requested, filter to those only
        if fields:
            result = {k: v for k, v in result.items() if k in fields}

        # Second layer: always strip admin fields for non-admin responses
        result = filter_admin_fields(result, user_role)

        return result