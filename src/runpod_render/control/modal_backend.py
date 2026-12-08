"""Client for the Modal workers (modal_workers/app.py), with the same interface as `RunPodClient`.

The scheduler, reconciler, compat facade and dashboard only speak the RunPod job API (`run`, `status`,
`health`, `cancel`). This client answers in the same shapes, so Modal runs side by side with RunPod:

  run(function, input)   Function.spawn({"input": ..., "submitted_at": ...}) -> RunAccepted(FunctionCall id)
  status(function, id)   FunctionCall.get(timeout=0) plus the worker's entry in the calls Dict ->
                         {"id", "status": IN_QUEUE|IN_PROGRESS|COMPLETED|FAILED|CANCELLED|TIMED_OUT,
                          "output"?, "error"?, "delayTime"?, "executionTime"?}, or None when Modal no longer
                         has the call (its result expired)
  health(function)       Function.get_current_stats() -> {"jobs": {inQueue, inProgress}, "workers": {running}}
  cancel(function, id)   FunctionCall.cancel()

Outcomes of `run` follow the same rule as RunPod: a refusal Modal reports before accepting the call (app or
function not deployed, bad credentials) is RunNotDelivered; anything else that fails is RunUncertain, and
the attempt waits for the worker's claim (video) instead of being resubmitted.

The Modal SDK is imported lazily, so the control plane runs without it when Modal is not configured.
Credentials: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment (the SDK reads them).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

from .runpod import RunAccepted, RunNotDelivered, RunOutcome, RunPodError, RunUncertain

log = logging.getLogger("runpod_render.modal")

# Modal Dict the workers write their state to (started/finished times); see modal_workers/app.py.
CALLS_DICT = "render-modal-calls"


class ModalError(RunPodError):
    """Modal could not be asked (transport, auth). A subclass of RunPodError, so callers catch both."""


class ModalClient:
    def __init__(self, app_name: str, *, environment: str | None = None, calls_dict: str = CALLS_DICT,
                 modal_module: Any = None) -> None:
        self.app_name = app_name
        self.environment = environment or None
        self.calls_dict = calls_dict
        self._modal = modal_module  # tests inject a fake
        self._functions: dict[str, Any] = {}
        self._dict: Any = None

    # ------------------------------------------------------------ SDK access
    @property
    def m(self):
        if self._modal is None:
            import modal

            self._modal = modal
        return self._modal

    def _function(self, name: str):
        fn = self._functions.get(name)
        if fn is None:
            fn = self.m.Function.from_name(self.app_name, name, environment_name=self.environment)
            self._functions[name] = fn
        return fn

    def _calls(self):
        if self._dict is None:
            self._dict = self.m.Dict.from_name(self.calls_dict, environment_name=self.environment,
                                               create_if_missing=True)
        return self._dict

    def _state(self, call_id: str) -> dict:
        try:
            state = self._calls().get(call_id)
        except Exception as exc:  # noqa: BLE001 - the state only refines the status; never fail on it
            log.warning("reading Modal call state of %s failed: %s", call_id, exc)
            return {}
        return state if isinstance(state, dict) else {}

    def _transport_errors(self) -> tuple[type[BaseException], ...]:
        e = self.m.exception
        return tuple(t for t in (getattr(e, "ConnectionError", None), getattr(e, "AuthError", None)) if t)

    def close(self) -> None:
        pass

    # ------------------------------------------------------------ RunPod-shaped API
    def run(self, endpoint_id: str, job_input: dict, *, webhook: str | None = None,
            execution_timeout_s: int | None = None) -> RunOutcome:
        # webhook / execution_timeout_s are RunPod features; the Modal function's own timeout applies.
        e = self.m.exception
        try:
            fn = self._function(endpoint_id)
            call = fn.spawn({"input": job_input, "submitted_at": time.time()})
        except (e.NotFoundError, e.AuthError, e.InvalidError) as exc:
            # Refused before Modal accepted a call: the app/function is not deployed, or the token is wrong.
            return RunNotDelivered(f"Modal refused the call: {type(exc).__name__}: {exc}"[:500], permanent=True)
        except Exception as exc:  # noqa: BLE001 - timeouts, broken connections: the call may exist
            return RunUncertain(f"{type(exc).__name__}: {exc}"[:500])
        call_id = call.object_id
        try:
            self._calls().put(call_id, {"status": "IN_QUEUE", "submitted_at": time.time(), "function": endpoint_id},
                              skip_if_exists=True)  # the worker may already have written IN_PROGRESS
        except Exception as exc:  # noqa: BLE001
            log.warning("recording Modal call %s failed: %s", call_id, exc)
        return RunAccepted(call_id)

    def status(self, endpoint_id: str, runpod_job_id: str) -> dict | None:
        e = self.m.exception
        try:
            call = self.m.FunctionCall.from_id(runpod_job_id)
        except e.NotFoundError:
            return None
        except self._transport_errors() as exc:
            raise ModalError(f"{type(exc).__name__}: {exc}") from exc
        state = self._state(runpod_job_id)
        view: dict = {"id": runpod_job_id, **_timings(state)}
        try:
            output = call.get(timeout=0)
        except (e.OutputExpiredError, e.NotFoundError):
            return None
        except e.FunctionTimeoutError as exc:
            return {**view, "status": "TIMED_OUT", "error": f"the Modal function timed out: {exc}"[:2000]}
        except (e.TimeoutError, TimeoutError):
            # Not finished yet. Modal 1.6.4's get(timeout=0) raises the *builtin* TimeoutError here; the
            # modal.exception one is kept for other SDK versions (raised last: the two above subclass it).
            return {**view, "status": "IN_PROGRESS" if state.get("status") == "IN_PROGRESS" else "IN_QUEUE"}
        except self._transport_errors() as exc:
            raise ModalError(f"{type(exc).__name__}: {exc}") from exc
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            status = "CANCELLED" if state.get("status") == "CANCELLED" else "FAILED"
            return {**view, "status": status, "error": f"{type(exc).__name__}: {exc}"[:2000]}
        if isinstance(output, dict) and output.get("error") and not output.get("image"):
            # Same rule as the RunPod SDK: a handler result with "error" is a failed job.
            return {**view, "status": "FAILED", "error": str(output["error"])[:2000], "output": output}
        return {**view, "status": "COMPLETED", "output": output}

    def health(self, endpoint_id: str) -> dict:
        try:
            stats = self._function(endpoint_id).get_current_stats()
        except Exception as exc:
            raise ModalError(f"{type(exc).__name__}: {exc}") from exc
        return {"jobs": {"inQueue": stats.backlog, "inProgress": getattr(stats, "num_running_inputs", 0)},
                "workers": {"running": stats.num_total_runners}}

    def cancel(self, endpoint_id: str, runpod_job_id: str) -> None:
        e = self.m.exception
        try:
            self.m.FunctionCall.from_id(runpod_job_id).cancel()
        except e.NotFoundError:
            return
        except Exception as exc:
            raise ModalError(f"cancel failed: {type(exc).__name__}: {exc}") from exc
        try:
            calls = self._calls()
            calls.put(runpod_job_id, {**self._state(runpod_job_id), "status": "CANCELLED"})
        except Exception as exc:  # noqa: BLE001
            log.warning("recording the cancel of %s failed: %s", runpod_job_id, exc)

    # ------------------------------------------------------------ dashboard
    def log_lines(self, call_id: str, *, follow: bool, tail: int = 500, timeout_s: float = 900) -> Iterator[str]:
        """The worker log of one call: its last `tail` lines, then (follow) new lines until quiet for timeout_s."""
        call = self.m.FunctionCall.from_id(call_id)
        for entry in call.logs.tail(tail):
            yield entry.message
        if follow:
            for entry in call.logs.stream(timeout=timeout_s):
                yield entry.message

    def app_url(self, workspace: str) -> str | None:
        if not workspace:
            return None
        return f"https://modal.com/apps/{workspace}/{self.environment or 'main'}/deployed/{self.app_name}"


def _timings(state: dict) -> dict:
    """RunPod's delayTime / executionTime (ms) from the worker's recorded times."""
    out = {}
    submitted, started, finished = state.get("submitted_at"), state.get("started_at"), state.get("finished_at")
    if isinstance(submitted, (int, float)) and isinstance(started, (int, float)):
        out["delayTime"] = max(0, int((started - submitted) * 1000))
    if isinstance(started, (int, float)) and isinstance(finished, (int, float)):
        out["executionTime"] = max(0, int((finished - started) * 1000))
    return out
