"""Agent Runtime — Manages agent process lifecycle and tool result state machine."""

import os
import signal
import subprocess
import logging
import uuid
import time
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from src.common.errors import JsonSerializationError, StateTransitionError
from src.agent.runtime_json_validator import validate_json_serializable

logger = logging.getLogger(__name__)


# ─── Agent process lifecycle states ───────────────────────────────────────────

class RuntimeState(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    CRASHED = "crashed"


# ─── Tool result state machine ────────────────────────────────────────────────

class RunState(Enum):
    """Durable state machine for tool result lifecycle.

    Valid transitions:
        PENDING  → RUNNING  (accepted for processing)
        RUNNING  → COMPLETED (successful terminal outcome)
        RUNNING  → FAILED    (unrecoverable error / serialization failure)
        PENDING  → FAILED    (validation failure before execution)
        RUNNING  → RUNNING   (idempotent re-entry)
        COMPLETED → COMPLETED (idempotent replay)
        FAILED   → FAILED    (idempotent replay)
    """
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


_STATE_TRANSITIONS: Dict[Tuple[RunState, RunState], str] = {
    (RunState.PENDING, RunState.RUNNING): "accepted",
    (RunState.RUNNING, RunState.COMPLETED): "succeeded",
    (RunState.RUNNING, RunState.FAILED): "errored",
    (RunState.PENDING, RunState.FAILED): "rejected",
    (RunState.RUNNING, RunState.RUNNING): "idempotent",
    (RunState.COMPLETED, RunState.COMPLETED): "idempotent",
    (RunState.FAILED, RunState.FAILED): "idempotent",
}


def _validate_transition(current: RunState, target: RunState) -> str:
    """Return the transition label or raise StateTransitionError."""
    label = _STATE_TRANSITIONS.get((current, target))
    if label is None:
        raise StateTransitionError(
            f"Invalid state transition: {current.value} \u2192 {target.value}"
        )
    if label == "idempotent":
        logger.debug("Idempotent state transition: %s \u2192 %s", current.value, target.value)
    return label


# ─── Durable result persistence ───────────────────────────────────────────────

class _DurableStore:
    """In-memory durable store that simulates a persistent DB backend."""

    def __init__(self) -> None:
        self._runs: Dict[str, Dict[str, Any]] = {}

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        return self._runs.get(run_id)

    def set(self, run_id: str, data: Dict[str, Any]) -> None:
        self._runs[run_id] = data

    def delete(self, run_id: str) -> None:
        self._runs.pop(run_id, None)

    def list_terminal(self) -> Dict[str, Dict[str, Any]]:
        return {k: v for k, v in self._runs.items()
                if v.get("state") in (RunState.COMPLETED.value, RunState.FAILED.value)}


# ─── Result Runtime ───────────────────────────────────────────────────────────

class ResultRuntime:
    """Manages tool result lifecycle with a durable state machine."""

    def __init__(self, max_retries: int = 3, retry_delay_s: float = 0.1):
        self._store = _DurableStore()
        self._locks: Dict[str, bool] = {}
        self._max_retries = max_retries
        self._retry_delay_s = retry_delay_s

    # ── Public API ──────────────────────────────────────────────────────────

    def submit(self, run_id: Optional[str] = None) -> str:
        """Create a new run in PENDING state."""
        run_id = run_id or str(uuid.uuid4())
        if self._store.get(run_id) is not None:
            logger.debug("Submit called for existing run %s (idempotent)", run_id)
            return run_id

        record = {
            "run_id": run_id,
            "state": RunState.PENDING.value,
            "result": None,
            "error": None,
            "retries": 0,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        self._store.set(run_id, record)
        logger.info("Run %s submitted (state=%s)", run_id, RunState.PENDING.value)
        return run_id

    def execute(self, run_id: str, tool_result: Any) -> Dict[str, Any]:
        """Process a tool result through the state machine."""
        record = self._store.get(run_id)
        if record is None:
            raise StateTransitionError(f"Run {run_id} not found")

        current = RunState(record["state"])

        if current in (RunState.COMPLETED, RunState.FAILED):
            logger.debug("Run %s already terminal (state=%s) — idempotent", run_id, current.value)
            return record

        _validate_transition(current, RunState.RUNNING)

        last_error: Optional[str] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                record["state"] = RunState.RUNNING.value
                record["updated_at"] = time.time()
                self._store.set(run_id, record)

                validate_json_serializable(tool_result)

                record["state"] = RunState.COMPLETED.value
                record["result"] = tool_result
                record["retries"] = attempt - 1
                record["updated_at"] = time.time()
                self._store.set(run_id, record)

                logger.info("Run %s completed (attempt %d/%d)", run_id, attempt, self._max_retries)
                return record

            except (JsonSerializationError, TypeError, ValueError) as exc:
                logger.error("Run %s serialization failure: %s", run_id, exc)
                record["state"] = RunState.FAILED.value
                record["error"] = str(exc)
                record["retries"] = attempt - 1
                record["updated_at"] = time.time()
                self._store.set(run_id, record)
                return record

            except Exception as exc:
                last_error = str(exc)
                logger.warning("Run %s attempt %d/%d failed: %s", run_id, attempt, self._max_retries, exc)
                if attempt < self._max_retries:
                    time.sleep(self._retry_delay_s)

        record["state"] = RunState.FAILED.value
        record["error"] = last_error
        record["retries"] = self._max_retries
        record["updated_at"] = time.time()
        self._store.set(run_id, record)
        logger.error("Run %s failed after %d retries", run_id, self._max_retries)
        return record

    def cancel(self, run_id: str) -> bool:
        """Cancel a run that is PENDING or RUNNING."""
        record = self._store.get(run_id)
        if record is None:
            return False
        current = RunState(record["state"])
        if current in (RunState.COMPLETED, RunState.FAILED):
            return False
        _validate_transition(current, RunState.FAILED)
        record["state"] = RunState.FAILED.value
        record["error"] = "cancelled"
        record["updated_at"] = time.time()
        self._store.set(run_id, record)
        logger.info("Run %s cancelled", run_id)
        return True

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        return self._store.get(run_id)

    def get_state(self, run_id: str) -> Optional[RunState]:
        record = self._store.get(run_id)
        if record is None:
            return None
        return RunState(record["state"])

    def terminal_outcomes(self) -> Dict[str, Dict[str, Any]]:
        return self._store.list_terminal()

    def acquire_lock(self, run_id: str) -> bool:
        if self._locks.get(run_id, False):
            return False
        self._locks[run_id] = True
        return True

    def release_lock(self, run_id: str) -> None:
        self._locks.pop(run_id, None)

    def is_locked(self, run_id: str) -> bool:
        return self._locks.get(run_id, False)


# ─── Legacy process-runtime class (unchanged API) ─────────────────────────────

class AgentRuntime:
    def __init__(self):
        self._processes: Dict[str, subprocess.Popen] = {}

    def start(self, agent_id: str, command: str, args: Optional[list] = None) -> bool:
        if agent_id in self._processes:
            logger.warning("Agent %s is already running", agent_id)
            return False

        try:
            proc = subprocess.Popen(
                [command] + (args or []),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,
            )
            self._processes[agent_id] = proc
            logger.info("Started agent %s (PID %d)", agent_id, proc.pid)
            return True
        except FileNotFoundError:
            logger.error("Command not found: %s", command)
            return False

    def stop(self, agent_id: str) -> bool:
        proc = self._processes.get(agent_id)
        if not proc:
            return False
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
            del self._processes[agent_id]
            logger.info("Stopped agent %s", agent_id)
            return True
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()
            del self._processes[agent_id]
            logger.warning("Force killed agent %s", agent_id)
            return True

    def get_status(self, agent_id: str) -> Optional[RuntimeState]:
        proc = self._processes.get(agent_id)
        if proc is None:
            return None
        return RuntimeState.RUNNING if proc.poll() is None else RuntimeState.CRASHED

    def list_agents(self) -> Dict[str, RuntimeState]:
        return {aid: self.get_status(aid) for aid in list(self._processes.keys())}

    def is_running(self, agent_id: str) -> bool:
        proc = self._processes.get(agent_id)
        return proc is not None and proc.poll() is None