"""Authenticated configuration, candidates and durable local lifecycle."""

import hmac
from uuid import UUID
from typing import Union

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.contracts.v2.lifecycle import Activate, InstallationUpdate
from app.contracts.v2.safety import Configuration, EvaluationResultV2
from app.contracts.v1.lifecycle import OperationReceipt
from app.contracts.v1.evaluation import EvaluationRequest, EvaluationResult
from app.core.errors import ExecutionError, InputError
from app.dependencies import get_settings
from app.preparation import observation_policy
from app.preparation.models import PrepareCandidate
from app.preparation.typed_replay import TypedReplay, TypedStep, step, evaluate as evaluate_typed
from app.preparation.storage import PreparationError

bearer = HTTPBearer(auto_error=False)


def require_admin(config=Depends(get_settings), credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    if config.admin_api_token is None:
        if config.configuration_store_dir is not None:
            raise HTTPException(503, "Administrative authentication is not configured")
        return  # Preserve legacy mode when the new lifecycle is disabled.
    supplied = credentials.credentials if credentials else ""
    if not supplied or not hmac.compare_digest(supplied.encode(), config.admin_api_token.get_secret_value().encode()):
        raise HTTPException(401, "Administrative authentication required", headers={"WWW-Authenticate": "Bearer"})


def manager(request: Request, _=Depends(require_admin)):
    service = getattr(request.app.state, "preparation", None)
    if service is None:
        raise HTTPException(503, "Local candidate preparation is not enabled")
    return service


def translate(action):
    try:
        return action()
    except PreparationError as exc:
        raise HTTPException(exc.status, detail=exc.document()) from exc


router = APIRouter(prefix="/admin/v1", tags=["configuration"])


@router.put("/configurations/{revision}")
def put_configuration(revision: str, body: Configuration, response: Response, service=Depends(manager)):
    created = translate(lambda: service.put(revision, body))
    response.status_code = 201 if created else 200
    return {"revision": revision, "stored": True, "activated": False}


@router.get("/configurations/{revision}", response_model=Configuration)
def get_configuration(revision: str, service=Depends(manager)):
    return translate(lambda: service.configuration(revision))


@router.post("/candidates", status_code=202, response_model=OperationReceipt)
def prepare_candidate(body: PrepareCandidate, tasks: BackgroundTasks,
                      idempotency_key: str = Header(..., min_length=1, max_length=200), service=Depends(manager)):
    operation_id = translate(lambda: service.submit(idempotency_key, body))
    tasks.add_task(service.prepare, operation_id)
    return service.receipt(operation_id)


@router.get("/operations/{operation_id}", response_model=OperationReceipt)
def get_operation(operation_id: str, service=Depends(manager)):
    return translate(lambda: service.receipt(operation_id))


@router.get("/candidates/{candidate_id}")
def get_candidate(candidate_id: str, service=Depends(manager)):
    return translate(lambda: service.candidate(candidate_id))


@router.post("/candidates/{candidate_id}/evaluations", response_model=Union[EvaluationResult, EvaluationResultV2])
def evaluate_candidate(candidate_id: str, body: EvaluationRequest, request: Request, service=Depends(manager)):
    try:
        result = translate(lambda: service.evaluate(candidate_id, body.features))
    except InputError as exc:
        raise HTTPException(400, detail=exc.document()) from exc
    except ExecutionError as exc:
        raise HTTPException(500, detail=exc.document()) from exc
    result["request_id"] = getattr(request.state, "request_id", None)
    return result


@router.post("/policy/evaluations")
def replay_policy(body: TypedReplay, service=Depends(manager)):
    return translate(lambda: observation_policy.checked(
        lambda: evaluate_typed(service, body, allow_vectors=True)
    ))


@router.post("/typed-policy/evaluations")
def replay_typed(body: TypedReplay, service=Depends(manager)):
    return translate(lambda: evaluate_typed(service, body))


@router.post("/policy/sessions/{session}/steps")
def replay_policy_step(session: UUID, body: TypedStep, service=Depends(manager)):
    return translate(lambda: observation_policy.checked(
        lambda: step(service, str(session), body, allow_vectors=True)
    ))


@router.post("/typed-policy/sessions/{session}/steps")
def replay_step(session: UUID, body: TypedStep, service=Depends(manager)):
    return translate(lambda: observation_policy.checked(lambda: step(service, str(session), body)))


@router.get("/status")
def get_status(policy_devices: bool = False, service=Depends(manager)):
    result = {"site_id": service.settings.installation_site_id, **service.store.counts(), "activation_supported": True, "lifecycle": service.lifecycle.status()}
    if policy_devices:
        from app.adapters.hardware import policy_accelerators
        result["policy_accelerators"] = policy_accelerators(service.settings)
    return result


@router.put("/installation")
def declare_installation(body: InstallationUpdate, idempotency_key: str = Header(..., min_length=1, max_length=200), service=Depends(manager)):
    return translate(lambda: service.lifecycle.declare(idempotency_key, body))


@router.get("/installation")
def get_installation(service=Depends(manager)):
    context_id = service.lifecycle.store.heads()["context_id"]
    return {"context_id": context_id, "installation": service.lifecycle.store.context(context_id) if context_id else None}


@router.post("/activations", status_code=202, response_model=OperationReceipt)
def activate_candidate(body: Activate, tasks: BackgroundTasks,
                       idempotency_key: str = Header(..., min_length=1, max_length=200), service=Depends(manager)):
    operation_id = translate(lambda: service.lifecycle.submit(idempotency_key, body))
    tasks.add_task(service.lifecycle.activate, operation_id)
    return service.lifecycle.receipt(operation_id)


@router.get("/activations/{activation_id}")
def get_activation(activation_id: str, service=Depends(manager)):
    document = translate(lambda: service.lifecycle.store.activation(activation_id))
    state = service.lifecycle.status()
    return {**document, "state": "active" if state["activation_id"] == activation_id else "superseded",
            "usable": state["ready"] and state["activation_id"] == activation_id}



@router.get("/observation-policy")
def observation_selection(service=Depends(manager)):
    return observation_policy.selected(service)


@router.put("/observation-policy")
def select_observation(body: observation_policy.SelectObservation, service=Depends(manager)):
    return translate(lambda: observation_policy.checked(lambda: observation_policy.select_policy(service, body)))


@router.post("/observation-policy/evaluations")
def evaluate_observation(body: observation_policy.ObservationFrames, service=Depends(manager)):
    return translate(lambda: observation_policy.checked(lambda: observation_policy.evaluate(service, body)))


@router.post("/observation-policy/sessions/{session}/steps")
def observe_policy_step(session: UUID, body: observation_policy.ObservationStep, service=Depends(manager)):
    from app.preparation.observation_stream import step

    return translate(lambda: observation_policy.checked(lambda: step(service, session, body.choice, body.frame)))


@router.delete("/policy/sessions/{session}")
@router.delete("/typed-policy/sessions/{session}")
def retire_replay_session(session: UUID, service=Depends(manager)):
    from app.preparation.session_retention import retire

    return translate(lambda: retire(service, session, selected=False))


@router.delete("/observation-policy/sessions/{session}")
def retire_observation_session(session: UUID, service=Depends(manager)):
    from app.preparation.session_retention import retire

    return translate(lambda: retire(service, session, selected=True))
