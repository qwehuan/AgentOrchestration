"""Tests for run detail API — admin-only field guard enforcement.

Covers the three acceptance scenarios:
  1. Authorized: admin user requests admin-only fields → succeeds
  2. Unauthorized: non-admin requests admin-only fields → 403
  3. Malformed/edge: non-admin requests only public fields → succeeds
"""

import pytest
from fastapi import HTTPException

from src.api.service import (
    ADMIN_ONLY_FIELDS,
    RunService,
    filter_admin_fields,
    validate_admin_fields_access,
)
from src.agent.registry import AgentRegistry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def registry():
    reg = AgentRegistry()
    agent_id = reg.register("test-agent", "worker.processor")
    return reg, agent_id


@pytest.fixture
def run_service(registry):
    reg, _ = registry
    return RunService(reg), reg


# ---------------------------------------------------------------------------
# validate_admin_fields_access — unit tests for the guard itself
# ---------------------------------------------------------------------------

class TestValidateAdminFieldsAccess:
    def test_admin_can_request_any_field(self):
        """Admin role → guard always passes."""
        # Should not raise
        validate_admin_fields_access(["config", "secrets"], "admin")
        validate_admin_fields_access(["id", "name", "config"], "admin")
        validate_admin_fields_access(None, "admin")

    def test_non_admin_no_fields_requested(self):
        """Non-admin with no specific fields → guard passes (default = public)."""
        validate_admin_fields_access(None, "user")

    def test_non_admin_public_fields_only(self):
        """Non-admin requesting only public fields → guard passes."""
        validate_admin_fields_access(["id", "name", "status"], "user")

    def test_non_admin_admin_field_requested(self):
        """Non-admin requesting an admin-only field → raises 403."""
        with pytest.raises(HTTPException) as exc:
            validate_admin_fields_access(["config"], "user")
        assert exc.value.status_code == 403
        assert "admin-only fields" in exc.value.detail.lower()

    def test_non_admin_multiple_forbidden_fields(self):
        """Non-admin requesting multiple forbidden fields → lists them all."""
        with pytest.raises(HTTPException) as exc:
            validate_admin_fields_access(["config", "secrets", "id"], "user")
        assert exc.value.status_code == 403
        assert "config" in exc.value.detail
        assert "secrets" in exc.value.detail

    def test_mixed_role_name_insensitive(self):
        """Role check is exact string match — 'Admin' != 'admin'."""
        with pytest.raises(HTTPException) as exc:
            validate_admin_fields_access(["config"], "Admin")
        assert exc.value.status_code == 403

    def test_empty_field_list(self):
        """Empty list behaves like None — no fields requested."""
        validate_admin_fields_access([], "user")
        validate_admin_fields_access([], "admin")


# ---------------------------------------------------------------------------
# filter_admin_fields — unit tests
# ---------------------------------------------------------------------------

class TestFilterAdminFields:
    def test_admin_gets_all_fields(self):
        data = {"id": "abc", "name": "test", "config": {"key": "secret"}}
        result = filter_admin_fields(data, "admin")
        assert result == data

    def test_non_admin_strips_admin_fields(self):
        data = {"id": "abc", "name": "test", "config": {"key": "secret"}}
        result = filter_admin_fields(data, "user")
        assert "config" not in result
        assert result["id"] == "abc"

    def test_non_admin_no_admin_fields_in_data(self):
        data = {"id": "abc", "name": "test"}
        result = filter_admin_fields(data, "user")
        assert result == data


# ---------------------------------------------------------------------------
# RunService.get_run_detail — integration tests
# ---------------------------------------------------------------------------

class TestRunServiceGetRunDetail:
    def test_admin_gets_full_detail(self, run_service):
        """Authorized: admin user receives all fields including admin-only."""
        service, reg = run_service
        agents = reg.list()
        agent_id = agents[0]["id"]

        result = service.get_run_detail(agent_id, user_role="admin")
        assert result["id"] == agent_id
        # Admin should see admin-only fields like config
        assert "config" in result

    def test_admin_gets_specific_admin_fields(self, run_service):
        """Authorized: admin can request specific admin-only fields."""
        service, reg = run_service
        agents = reg.list()
        agent_id = agents[0]["id"]

        result = service.get_run_detail(
            agent_id, user_role="admin", fields=["config", "id"]
        )
        assert "config" in result
        assert "id" in result
        assert "name" not in result  # wasn't requested

    def test_non_admin_no_fields_gets_public_only(self, run_service):
        """Unauthorized: non-admin with no field filter gets public subset."""
        service, reg = run_service
        agents = reg.list()
        agent_id = agents[0]["id"]

        result = service.get_run_detail(agent_id, user_role="user")
        # Should have public fields, but not admin-only
        assert "id" in result
        assert "config" not in result
        assert "api_key" not in result

    def test_non_admin_requesting_admin_field_gets_403(self, run_service):
        """Unauthorized: non-admin requesting admin-only fields → 403."""
        service, reg = run_service
        agents = reg.list()
        agent_id = agents[0]["id"]

        with pytest.raises(HTTPException) as exc:
            service.get_run_detail(
                agent_id, user_role="user", fields=["config"]
            )
        assert exc.value.status_code == 403

    def test_non_admin_requesting_public_field_succeeds(self, run_service):
        """Malformed/edge: non-admin requesting public fields → OK."""
        service, reg = run_service
        agents = reg.list()
        agent_id = agents[0]["id"]

        result = service.get_run_detail(
            agent_id, user_role="user", fields=["id", "name", "status"]
        )
        assert result["id"] == agent_id
        assert result["name"] == "test-agent"

    def test_nonexistent_run_returns_404(self, run_service):
        """Nonexistent agent_id → 404."""
        service, _ = run_service
        with pytest.raises(HTTPException) as exc:
            service.get_run_detail("nonexistent-id", user_role="admin")
        assert exc.value.status_code == 404

    def test_nonexistent_run_non_admin_also_404(self, run_service):
        """Nonexistent agent_id also 404 for non-admin (no admin field request)."""
        service, _ = run_service
        with pytest.raises(HTTPException) as exc:
            service.get_run_detail("nonexistent-id", user_role="user")
        assert exc.value.status_code == 404

    def test_empty_string_agent_id_returns_404(self, run_service):
        """Malformed: empty agent_id → no agent found → 404."""
        service, _ = run_service
        with pytest.raises(HTTPException) as exc:
            service.get_run_detail("", user_role="user")
        assert exc.value.status_code == 404

    def test_admin_only_fields_constant_is_sane(self):
        """ADMIN_ONLY_FIELDS should contain expected sensitive field names."""
        assert "config" in ADMIN_ONLY_FIELDS
        assert "api_key" in ADMIN_ONLY_FIELDS
        assert "secrets" in ADMIN_ONLY_FIELDS
        assert "internal_metadata" in ADMIN_ONLY_FIELDS