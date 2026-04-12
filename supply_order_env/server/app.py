from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, Optional
import uvicorn

# try:
#     from ..models import SupplierAction, SupplierObservation, SupplierState
#     from .supply_order_env_environment import SupplierEnvironment
# except ImportError:
from models import SupplierAction, SupplierObservation, SupplierState
from .supply_order_env_environment import SupplierEnvironment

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
    description="Multi-SKU, multi-supplier OpenEnv RL environment.",
    version="2.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/metadata")
def metadata():
    env = SupplierEnvironment()
    return env.metadata()


@app.post("/reset", response_model=SupplierObservation)
def reset(req: ResetRequest=ResetRequest()):
    env = get_or_create(req.session_id, task=req.task or "medium")
    obs = env.reset(task=req.task)
    return obs.model_dump()


@app.post("/step", response_model=StepResult)
def step(req: StepRequest):
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")
    obs, reward, done, info = env.step(req.action)
    return StepResult(observation=obs.model_dump(), reward=reward, done=done, info=info)


@app.post("/state", response_model=SupplierState)
def state(req: StateRequest=StateRequest()):
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")
    return env.state().model_dump()


@app.post("/close")
def close(req: StateRequest=StateRequest()):
    if req.session_id in _sessions:
        _sessions[req.session_id].close()
        del _sessions[req.session_id]
    return {"closed": True}

@app.get("/tasks")
def list_tasks():
    """List all available tasks with metadata. Required by OpenEnv validator."""
    return {
        "tasks": [
            {
                "id": "easy",
                "name": "Prevent Stockout",
                "description": "Manage SKU-A over 14 days. Deterministic demand, fixed lead time. Avoid stockouts.",
                "difficulty": "easy",
                "episode_length": 14,
                "score_range": [0.01, 0.99],
            },
            {
                "id": "medium",
                "name": "Minimise Total Cost",
                "description": "Manage 3 SKUs over 30 days. Stochastic demand, variable lead times. Balance cost vs service level.",
                "difficulty": "medium",
                "episode_length": 30,
                "score_range": [0.01, 0.99],
            },
            {
                "id": "hard",
                "name": "Seasonal Demand + Budget Cap",
                "description": "All 3 SKUs over 60 days. Seasonal demand, $500 budget cap per order. Anticipate peaks.",
                "difficulty": "hard",
                "episode_length": 60,
                "score_range": [0.01, 0.99],
            },
        ]
    }
 
 
class GradeRequest(BaseModel):
    session_id: str = "default"
 
 
@app.post("/grade")
def grade_episode(req: GradeRequest):
    """Return the current grader score for an active session. Score is in (0.01, 0.99)."""
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")
    state = env.state()
    return {
        "session_id": req.session_id,
        "task": state.task,
        "score": state.current_score,
        "done": state.done,
        "step_count": state.step_count,
        "stockout_days_by_sku": state.stockout_days_by_sku,
        "total_cost": state.total_cost,
    }

def main():
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

if __name__ == "__main__":
    main()