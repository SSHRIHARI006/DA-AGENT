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

    def run_code(self, code_content: str, dataset_dir: str, timeout_seconds: int = 30) -> ExecutionResult:
        """
        Execute `code_content` inside a sandbox mounted at `dataset_dir`.
        Returns created artifacts relative to `dataset_dir` in `artifact_paths`.
        """
        with self._run_lock:
            os.makedirs(dataset_dir, exist_ok=True)

            script_filename = f"worker_exec_{threading.get_ident()}.py"
            script_path = os.path.join(dataset_dir, script_filename)

            # Snapshot files before execution
            before_files = set()
            for root, _, files in os.walk(dataset_dir):
                for fn in files:
                    before_files.add(os.path.relpath(os.path.join(root, fn), dataset_dir))

            with open(script_path, "w", encoding="utf-8") as file_obj:
                file_obj.write(code_content)

            container = None
            try:
                container = self.client.containers.create(
                    image=self.image_name,
                    command=f"python /workspace/{script_filename}",
                    volumes={dataset_dir: {"bind": "/workspace", "mode": "rw"}},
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

                # Snapshot after execution and compute new artifacts (excluding our script)
                after_files = set()
                for root, _, files in os.walk(dataset_dir):
                    for fn in files:
                        rel = os.path.relpath(os.path.join(root, fn), dataset_dir)
                        after_files.add(rel)

                created = sorted(list(after_files - before_files))
                # Remove the script file from created if present
                if script_filename in created:
                    created.remove(script_filename)

                artifact_paths = created if created else None

                return ExecutionResult(
                    success=exit_code == 0,
                    exit_code=exit_code,
                    stdout=stdout,
                    stderr=stderr,
                    artifact_path=None,
                    artifact_paths=artifact_paths,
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
                    artifact_paths=None,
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
                        artifact_paths=None,
                    )
                return ExecutionResult(
                    success=False,
                    exit_code=1,
                    stdout="",
                    stderr=str(exc),
                    artifact_paths=None,
                )
            finally:
                if container is not None:
                    try:
                        container.remove(force=True)
                    except Exception:
                        pass
                if os.path.exists(script_path):
                    os.remove(script_path)
