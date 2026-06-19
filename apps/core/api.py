import os
import shutil
import json

import pandas as pd
from django.conf import settings
from apps.agents.graph import agent_brain
from apps.sandbox.manager import SandboxManager
from apps.sandbox.schemas import ExecutionRequest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from ninja import File, Router, Schema
from ninja.errors import HttpError
from ninja.files import UploadedFile
from ingestion.csv_extractor import CSVExtractor


def serialize_messages(messages):
    serialized = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            serialized.append({"role": "human", "content": msg.content})
        elif isinstance(msg, AIMessage):
            serialized.append({"role": "ai", "content": msg.content})
        elif isinstance(msg, SystemMessage):
            serialized.append({"role": "system", "content": msg.content})
        else:
            serialized.append({"role": "human", "content": str(msg.content)})
    return serialized


def deserialize_messages(serialized_list):
    messages = []
    for msg in serialized_list:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "human":
            messages.append(HumanMessage(content=content))
        elif role == "ai":
            messages.append(AIMessage(content=content))
        elif role == "system":
            messages.append(SystemMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))
    return messages

router = Router()


class QueryRequest(Schema):
    dataset_id: str
    parquet_filename: str | None = None
    query: str

@router.get("/health")
def health_check(request):
    """
    Verifies that the API backend is healthy.
    """
    return {"status": "healthy", "engine": "Django Ninja"}

@router.get("/test-ollama")
def test_ollama(request):
    """
    Validates that the local Qwen Coder model is active and responding.
    """
    try:
        llm = ChatOllama(model="qwen2.5-coder:1.5b")
        response = llm.invoke("Respond with exactly the word 'Ready'.")
        return {"ollama_status": "connected", "response": response.content.strip()}
    except Exception as e:
        return {"ollama_status": "failed", "error": str(e)}


@router.post("/upload")
def upload_dataset(request, file: UploadedFile = File(...)):
    media_dir = os.path.join(settings.BASE_DIR, "media")
    os.makedirs(media_dir, exist_ok=True)

    import uuid

    dataset_id = uuid.uuid4().hex
    dataset_dir = os.path.join(media_dir, dataset_id)
    original_dir = os.path.join(dataset_dir, "original")
    parquet_dir = os.path.join(dataset_dir, "parquet")
    images_dir = os.path.join(dataset_dir, "images")
    os.makedirs(original_dir, exist_ok=True)
    os.makedirs(parquet_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)

    source_name = os.path.basename(file.name)
    original_path = os.path.join(original_dir, source_name)
    with open(original_path, "wb") as f:
        f.write(file.read())

    extractor = CSVExtractor()
    try:
        metadata = extractor.extract_metadata(original_path)
        parquet_filename = f"{os.path.splitext(source_name)[0]}_current_state.parquet"
        target_parquet_path = os.path.join(parquet_dir, parquet_filename)
        extractor.convert_to_parquet(original_path, target_parquet_path)

        return {
            "message": "File successfully ingested and converted.",
            "dataset_id": dataset_id,
            "target_file": f"parquet/{parquet_filename}",
            "metadata": metadata.model_dump(),
        }
    except Exception as e:
        if os.path.exists(original_path):
            os.remove(original_path)
        raise HttpError(500, f"Ingestion failed: {str(e)}")


class ResetRequest(Schema):
    dataset_id: str


@router.post("/reset")
def reset_session(request, payload: ResetRequest):
    media_dir = os.path.join(settings.BASE_DIR, "media")
    dataset_id = payload.dataset_id
    if not dataset_id:
        raise HttpError(400, "dataset_id is required")

    dataset_dir = os.path.join(media_dir, dataset_id)
    if not os.path.exists(dataset_dir):
        raise HttpError(404, f"Dataset not found: {dataset_id}")

    session_state_path = os.path.join(dataset_dir, "session_state.json")
    if os.path.exists(session_state_path):
        try:
            os.remove(session_state_path)
        except Exception as exc:
            raise HttpError(500, f"Failed to delete session state: {str(exc)}")

    canonical_parquet_path = os.path.join(dataset_dir, "current_state.parquet")
    if os.path.exists(canonical_parquet_path):
        try:
            os.remove(canonical_parquet_path)
        except Exception as exc:
            raise HttpError(500, f"Failed to delete working parquet: {str(exc)}")

    images_dir = os.path.join(dataset_dir, "images")
    if os.path.exists(images_dir):
        try:
            shutil.rmtree(images_dir)
            os.makedirs(images_dir, exist_ok=True)
        except Exception:
            pass

    return {"status": "success", "message": "Session reset successfully."}


@router.post("/test-sandbox")
def test_sandbox_execution(request, payload: ExecutionRequest):
    manager = SandboxManager()
    media_dir = os.path.join(settings.BASE_DIR, "media")
    os.makedirs(media_dir, exist_ok=True)
    result = manager.run_code(
        code_content=payload.code,
        dataset_dir=media_dir,
    )
    return result.model_dump()


@router.post("/analyze")
def run_analytics_query(request, payload: QueryRequest):
    media_dir = os.path.join(settings.BASE_DIR, "media")

    dataset_id = payload.dataset_id
    if not dataset_id:
        raise HttpError(400, "dataset_id is required")

    dataset_dir = os.path.join(media_dir, dataset_id)
    if not os.path.exists(dataset_dir):
        raise HttpError(404, f"Dataset not found: {dataset_id}")

    parquet_rel = payload.parquet_filename
    if parquet_rel:
        parquet_path = os.path.join(dataset_dir, parquet_rel)
    else:
        parquet_folder = os.path.join(dataset_dir, "parquet")
        candidates = []
        if os.path.exists(parquet_folder):
            for fn in os.listdir(parquet_folder):
                if fn.endswith("_current_state.parquet") or fn.endswith(".parquet"):
                    candidates.append(os.path.join(parquet_folder, fn))
        if not candidates:
            raise HttpError(404, "No parquet file found for dataset.")
        parquet_path = candidates[0]

    if not os.path.exists(parquet_path):
        raise HttpError(404, f"Parquet file not found: {parquet_path}")

    session_state_path = os.path.join(dataset_dir, "session_state.json")
    messages = []
    completed_tasks_history = []
    if os.path.exists(session_state_path):
        try:
            with open(session_state_path, "r", encoding="utf-8") as f:
                saved_state = json.load(f)
            messages = deserialize_messages(saved_state.get("messages", []))
            completed_tasks_history = saved_state.get("completed_tasks", [])
        except Exception:
            pass

    messages.append(HumanMessage(content=payload.query))

    query_lower = payload.query.strip().lower()
    if query_lower in ["hello", "hi", "hey", "greetings", "test"]:
        final_answer = "Hello! I am ready to analyze your dataset. Ask me anything about the data."
        messages.append(AIMessage(content=final_answer))
        serialized_state = {
            "messages": serialize_messages(messages),
            "completed_tasks": completed_tasks_history,
        }
        try:
            with open(session_state_path, "w", encoding="utf-8") as f:
                json.dump(serialized_state, f, indent=2)
        except Exception:
            pass
        return {
            "execution_steps": [],
            "final_answer": final_answer,
            "dataset_id": dataset_id,
        }
    elif query_lower in ["thanks", "thank you"]:
        final_answer = "You are welcome! Let me know if you need any other analysis or visualizations."
        messages.append(AIMessage(content=final_answer))
        serialized_state = {
            "messages": serialize_messages(messages),
            "completed_tasks": completed_tasks_history,
        }
        try:
            with open(session_state_path, "w", encoding="utf-8") as f:
                json.dump(serialized_state, f, indent=2)
        except Exception:
            pass
        return {
            "execution_steps": [],
            "final_answer": final_answer,
            "dataset_id": dataset_id,
        }

    canonical_parquet_path = os.path.join(dataset_dir, "current_state.parquet")
    if not os.path.exists(canonical_parquet_path):
        try:
            shutil.copy2(parquet_path, canonical_parquet_path)
        except Exception as exc:
            raise HttpError(500, f"Failed to prepare working parquet file: {str(exc)}")

    try:
        df = pd.read_parquet(canonical_parquet_path)
        dataset_schema = {
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "columns": list(df.columns),
            "column_types": {column: str(dtype) for column, dtype in df.dtypes.items()},
            "null_counts": {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
        }
    except Exception as exc:
        raise HttpError(500, f"Failed to read parquet file: {str(exc)}")

    initial_state = {
        "messages": messages,
        "dataset_schema": dataset_schema,
        "parquet_filename": "current_state.parquet",
        "dataset_id": dataset_id,
        "execution_plan": [],
        "current_task_index": 0,
        "completed_tasks": [],
    }

    try:
        final_output = agent_brain.invoke(initial_state)
    except Exception as exc:
        raise HttpError(500, f"Analyze pipeline failed: {str(exc)}")

    final_message = final_output["messages"][-1]
    final_answer = getattr(final_message, "content", str(final_message))

    media_base = getattr(settings, "MEDIA_URL", "/media/")
    execution_steps = final_output.get("completed_tasks", [])
    images_dir = os.path.join(dataset_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    image_exts = {".png", ".jpg", ".jpeg", ".svg", ".pdf"}

    for step in execution_steps:
        artifact_urls = []
        new_rel_paths = []
        for rel in step.get("artifact_paths", []) or []:
            abs_path = os.path.join(dataset_dir, rel)
            if not os.path.exists(abs_path):
                continue

            _, ext = os.path.splitext(rel)
            if ext.lower() in image_exts:
                dst = os.path.join(images_dir, os.path.basename(rel))
                try:
                    shutil.move(abs_path, dst)
                    rel_path = os.path.relpath(dst, dataset_dir)
                except Exception:
                    rel_path = rel
            else:
                rel_path = rel

            new_rel_paths.append(rel_path)
            url = os.path.join(media_base, dataset_id, rel_path).replace("\\", "/")
            artifact_urls.append(url)

        step["artifact_paths"] = new_rel_paths
        step["artifact_urls"] = artifact_urls

    completed_tasks_history.extend(execution_steps)
    serialized_state = {
        "messages": serialize_messages(final_output["messages"]),
        "completed_tasks": completed_tasks_history,
    }
    try:
        with open(session_state_path, "w", encoding="utf-8") as f:
            json.dump(serialized_state, f, indent=2)
    except Exception:
        pass

    return {
        "execution_steps": execution_steps,
        "final_answer": final_answer,
        "dataset_id": dataset_id,
    }