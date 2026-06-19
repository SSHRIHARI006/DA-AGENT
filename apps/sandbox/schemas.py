from typing import Optional

from pydantic import BaseModel


class ExecutionRequest(BaseModel):
    code: str
    target_parquet_filename: str


class ExecutionResult(BaseModel):
    success: bool
    exit_code: int
    stdout: str
    stderr: str
    artifact_path: Optional[str] = None
    artifact_paths: Optional[list[str]] = None
