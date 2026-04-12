from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, Optional
import uvicorn

from models import SupplierAction, SupplierObservation, SupplierState
from server.supply_order_env_environment import SupplierEnvironment


_sessions: Dict[str, SupplierEnvironment] = {}


def get_or_create(session_id: str, task: str = "medium") -> SupplierEnvironment:
    if session_id not in _sessions:
        _sessions[session_id] = SupplierEnvironment(task=task)
    return _sessions[session_id]


class ResetRequest(BaseModel):
    session_id: str = "default"
    task: Optional[str] = "medium"


class StepRequest(BaseModel):
    session_id: str = "default"
    action: SupplierAction


class StateRequest(BaseModel):
    session_id: str = "default"


class StepResult(BaseModel):
    observation: SupplierObservation
    reward: float
    done: bool
    info: Dict[str, Any]


app = FastAPI(
    title="Supplier Order Timing Environment",
    description="OpenEnv-compliant RL environment for supplier inventory management.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metadata")
def metadata():
    env = SupplierEnvironment()
    return env.metadata()


@app.post("/reset", response_model=SupplierObservation)
def reset(req: ResetRequest = ResetRequest()):
    env = get_or_create(req.session_id, task=req.task or "medium")
    obs = env.reset(task=req.task)
    return obs


@app.post("/step", response_model=StepResult)
def step(req: StepRequest):
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")
    obs, reward, done, info = env.step(req.action)
    return StepResult(observation=obs, reward=reward, done=done, info=info)


@app.post("/state", response_model=SupplierState)
def state(req: StateRequest = StateRequest()):
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")
    return env.state()


@app.post("/close")
def close(req: StateRequest = StateRequest()):
    if req.session_id in _sessions:
        _sessions[req.session_id].close()
        del _sessions[req.session_id]
    return {"closed": True}

def main():
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

if __name__ == "__main__":
    main()