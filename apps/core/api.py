import os

from django.conf import settings
from apps.sandbox.manager import SandboxManager
from apps.sandbox.schemas import ExecutionRequest
from langchain_ollama import ChatOllama
from ninja import File, Router
from ninja.errors import HttpError
from ninja.files import UploadedFile
from ingestion.csv_extractor import CSVExtractor

router = Router()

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

    source_name = os.path.basename(file.name)
    temp_source_path = os.path.join(media_dir, source_name)
    with open(temp_source_path, "wb") as f:
        f.write(file.read())

    extractor = CSVExtractor()
    try:
        metadata = extractor.extract_metadata(temp_source_path)
        parquet_filename = f"{os.path.splitext(source_name)[0]}_current_state.parquet"
        target_parquet_path = os.path.join(media_dir, parquet_filename)
        extractor.convert_to_parquet(temp_source_path, target_parquet_path)

        if os.path.exists(temp_source_path):
            os.remove(temp_source_path)

        return {
            "message": "File successfully ingested and converted.",
            "target_file": parquet_filename,
            "metadata": metadata.model_dump(),
        }
    except Exception as e:
        if os.path.exists(temp_source_path):
            os.remove(temp_source_path)
        raise HttpError(500, f"Ingestion failed: {str(e)}")


@router.post("/test-sandbox")
def test_sandbox_execution(request, payload: ExecutionRequest):
    manager = SandboxManager()
    result = manager.run_code(
        code_content=payload.code,
        parquet_filename=payload.target_parquet_filename,
    )
    return result.model_dump()