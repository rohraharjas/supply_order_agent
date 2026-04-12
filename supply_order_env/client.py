"""Supply Order Env Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import SupplierAction, SupplierObservation, SupplierState


class SupplyOrderEnv(
    EnvClient[SupplierAction, SupplierObservation, SupplierState]
):
    """
    Client for the Supply Order Env Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with SupplyOrderEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.echoed_message)
        ...
        ...     result = client.step(SupplierAction(message="Hello!"))
        ...     print(result.observation.echoed_message)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = SupplyOrderEnv.from_docker_image("supply_order_env-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(SupplierAction(message="Test"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: SupplierAction) -> Dict:
        """
        Convert SupplierAction to JSON payload for step message.

        Args:
            action: SupplierAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "message": action.message,
        }

    def _parse_result(self, payload: Dict) -> StepResult[SupplierObservation]:
        """
        Parse server response into StepResult[SupplierObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with SupplierObservation
        """
        obs_data = payload.get("observation", {})
        observation = SupplierObservation(
            echoed_message=obs_data.get("echoed_message", ""),
            message_length=obs_data.get("message_length", 0),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> SupplierState:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
