import os
import threading

import docker
from django.conf import settings
from requests.exceptions import ReadTimeout

from apps.sandbox.schemas import ExecutionResult


class SandboxManager:
    _instance = None
    _instance_lock = threading.Lock()
    _run_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance.client = docker.from_env()
                cls._instance.image_name = "da-agent-sandbox:latest"
            return cls._instance

    def run_code(self, code_content: str, parquet_filename: str, timeout_seconds: int = 30) -> ExecutionResult:
        with self._run_lock:
            media_dir = os.path.join(settings.BASE_DIR, "media")
            os.makedirs(media_dir, exist_ok=True)

            script_filename = f"worker_exec_{threading.get_ident()}.py"
            script_path = os.path.join(media_dir, script_filename)

            with open(script_path, "w", encoding="utf-8") as file_obj:
                file_obj.write(code_content)

            container = None
            try:
                container = self.client.containers.create(
                    image=self.image_name,
                    command=f"python /workspace/{script_filename}",
                    volumes={media_dir: {"bind": "/workspace", "mode": "rw"}},
                    working_dir="/workspace",
                    network_disabled=True,
                    mem_limit="512m",
                    nano_cpus=1_000_000_000,
                    detach=True,
                )

                container.start()
                result = container.wait(timeout=timeout_seconds)
                exit_code = int(result.get("StatusCode", 1))

                stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
                stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")

                artifact_path = None
                if parquet_filename:
                    candidate = os.path.join(media_dir, parquet_filename)
                    if os.path.exists(candidate):
                        artifact_path = candidate

                return ExecutionResult(
                    success=exit_code == 0,
                    exit_code=exit_code,
                    stdout=stdout,
                    stderr=stderr,
                    artifact_path=artifact_path,
                )
            except ReadTimeout:
                if container is not None:
                    try:
                        container.kill()
                    except Exception:
                        pass
                return ExecutionResult(
                    success=False,
                    exit_code=124,
                    stdout="",
                    stderr=f"Execution timed out after {timeout_seconds}s.",
                )
            except Exception as exc:
                if "timed out" in str(exc).lower() or "timeout" in str(exc).lower():
                    if container is not None:
                        try:
                            container.kill()
                        except Exception:
                            pass
                    return ExecutionResult(
                        success=False,
                        exit_code=124,
                        stdout="",
                        stderr=f"Execution timed out after {timeout_seconds}s.",
                    )
                return ExecutionResult(
                    success=False,
                    exit_code=1,
                    stdout="",
                    stderr=str(exc),
                )
            finally:
                if container is not None:
                    try:
                        container.remove(force=True)
                    except Exception:
                        pass
                if os.path.exists(script_path):
                    os.remove(script_path)
