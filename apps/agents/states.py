from typing import Any, Dict, List, Sequence, TypedDict

from langchain_core.messages import BaseMessage

from apps.agents.schemas import SingleTask


class GlobalState(TypedDict):
    """
    The global state object accessible by the Orchestrator and Synthesizer nodes.
    Tracks context, history, schemas, and the overarching project pipeline.
    """

    messages: Sequence[BaseMessage]
    dataset_schema: Dict[str, Any]
    parquet_filename: str
    dataset_id: str
    execution_plan: List[SingleTask]
    current_task_index: int
    completed_tasks: List[Dict[str, Any]]


class WorkerState(TypedDict):
    """
    The isolated, minimal state object context passed to local Qwen worker nodes.
    Prevents prompt context bloat on local CPU infrastructures.
    """

    task_instruction: str
    dataset_schema: Dict[str, Any]
    current_code: str
    exit_code: int
    traceback: str
    retry_count: int
