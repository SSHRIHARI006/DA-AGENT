import os
from typing import Any, Dict

import chainlit as cl
import httpx

DJANGO_API_URL = os.getenv("DJANGO_API_URL", "http://127.0.0.1:8000/api/core")


def _format_metadata(data: Dict[str, Any]) -> str:
    meta = data["metadata"]
    lines = [
        "### Dataset Successfully Ingested",
        f"- **Standardized File**: {data['target_file']}",
        f"- **Total Records**: {meta['total_rows']:,} rows | {meta['total_columns']:,} columns",
        "",
        "**Detected Column Schema Footprint:**",
    ]

    for column, dtype in meta["column_types"].items():
        null_count = int(meta["null_counts"].get(column, 0))
        null_suffix = f" ({null_count:,} nulls)" if null_count > 0 else ""
        lines.append(f"- `{column}`: *{dtype}*{null_suffix}")

    return "\n".join(lines)


async def ingest_file(file_path: str, file_name: str) -> bool:
    message = cl.Message(content=f"Ingesting `{file_name}` via Django pipeline...")
    await message.send()

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            with open(file_path, "rb") as handle:
                response = await client.post(
                    f"{DJANGO_API_URL}/upload",
                    files={"file": (file_name, handle, "text/csv")},
                )
    except Exception as exc:
        message.content = f"Ingestion request failed: {exc}"
        await message.update()
        return False

    if response.status_code == 200:
        data = response.json()
        cl.user_session.set("dataset_id", data.get("dataset_id"))
        cl.user_session.set("parquet_filename", data.get("target_file"))
        message.content = _format_metadata(data)
        await message.update()
        
        actions = [
            cl.Action(name="switch_dataset", payload={"value": "switch"}, label="Switch Dataset"),
            cl.Action(name="reset_session", payload={"value": "reset"}, label="Reset Conversation"),
        ]
        await cl.Message(content="You can now ask questions about the dataset. Use the buttons below or commands /switch and /reset to manage your session.", actions=actions).send()
        return True
    else:
        message.content = f"Ingestion failed ({response.status_code}): {response.text}"
        await message.update()
        return False


async def handle_file_upload_flow() -> bool:
    files = await cl.AskFileMessage(
        content="Please upload a CSV dataset (max 50MB) to begin analysis.",
        accept=["text/csv"],
        max_size_mb=50,
    ).send()

    if not files:
        return False

    uploaded_file = files[0]
    return await ingest_file(uploaded_file.path, uploaded_file.name)


@cl.on_chat_start
async def start() -> None:
    cl.user_session.set("parquet_filename", None)
    cl.user_session.set("dataset_id", None)

    welcome_content = (
        "# Enterprise Agentic Data Analyst\n"
        "Welcome. I am an advanced multi-agent AI assistant configured to perform analysis, "
        "data cleaning, mutations, visualization, and predictive modeling on your data.\n\n"
        "### Features Included:\n"
        "- **Multi-turn Memory**: Retains mutations and details from previous queries.\n"
        "- **Self-Healing Data Validation**: Code execution is validated against strict data quality checks.\n"
        "- **Dataset Switcher**: Switch to a different dataset at any time without restarting.\n\n"
        "To begin, please click the button below to upload your CSV file."
    )
    
    actions = [
        cl.Action(name="switch_dataset", payload={"value": "switch"}, label="Upload CSV Dataset")
    ]
    await cl.Message(content=welcome_content, actions=actions).send()


@cl.action_callback("switch_dataset")
async def on_switch_dataset(action: cl.Action):
    await handle_file_upload_flow()
    try:
        await cl.context.emitter.task_end()
    except Exception:
        pass


@cl.action_callback("reset_session")
async def on_reset_session(action: cl.Action):
    await handle_reset_flow()
    try:
        await cl.context.emitter.task_end()
    except Exception:
        pass


async def handle_reset_flow():
    dataset_id = cl.user_session.get("dataset_id")
    if not dataset_id:
        await cl.Message(content="No active dataset session to reset.").send()
        return

    message = cl.Message(content="Resetting conversation history and restoring dataset...")
    await message.send()

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{DJANGO_API_URL}/reset",
                json={"dataset_id": dataset_id}
            )
    except Exception as exc:
        message.content = f"Reset request failed: {exc}"
        await message.update()
        return

    if response.status_code == 200:
        message.content = "Conversation history and dataset changes have been successfully reset."
        await message.update()
    else:
        message.content = f"Reset failed ({response.status_code}): {response.text}"
        await message.update()


@cl.on_message
async def main(message: cl.Message) -> None:
    csv_elements = [el for el in message.elements if el.name.lower().endswith(".csv") or (getattr(el, "mime", "") and "csv" in el.mime.lower())]
    if csv_elements:
        success = await ingest_file(csv_elements[0].path, csv_elements[0].name)
        if not success:
            return
        content = message.content.strip()
        if not content or content.lower() == csv_elements[0].name.lower():
            return
    else:
        content = message.content.strip()

    if content.lower() in ["/switch", "/upload", "switch dataset"]:
        await handle_file_upload_flow()
        return
    elif content.lower() in ["/reset", "reset", "reset conversation"]:
        await handle_reset_flow()
        return
    elif content.lower() in ["/help", "help"]:
        help_text = (
            "### Help Menu\n"
            "- **/switch** or **/upload**: Upload a new CSV dataset.\n"
            "- **/reset**: Reset the current session, restoring the dataset to its original shape and clearing history.\n"
            "- **Ask questions**: Ask anything about the dataset, such as 'Plot the distribution of Age' or 'impute missing values'."
        )
        await cl.Message(content=help_text).send()
        return

    dataset_id = cl.user_session.get("dataset_id")
    parquet_filename = cl.user_session.get("parquet_filename")
    if not dataset_id:
        await cl.Message(content="Please upload a valid dataset first. Click the button above to upload.").send()
        return

    payload = {
        "dataset_id": dataset_id,
        "parquet_filename": parquet_filename,
        "query": content,
    }

    async with cl.Step(name="Multi-Agent Core Orchestrator Running") as step:
        step.input = content
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                response = await client.post(f"{DJANGO_API_URL}/analyze", json=payload)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            step.output = f"Analysis request failed: {exc}"
            await cl.Message(content=f"Analysis request failed before reaching the backend server: {str(exc)}").send()
            return

    if response.status_code != 200:
        await cl.Message(content=f"Analysis failed ({response.status_code}): {response.text}").send()
        return

    result = response.json()
    for step_log in result.get("execution_steps", []):
        cached_tag = " [CACHED]" if step_log.get("cached", False) else ""
        title = f"Worker: {step_log['worker_type'].upper()} (Task {step_log['task_id']}){cached_tag}"
        async with cl.Step(name=title) as sub_step:
            status = "SUCCESS" if step_log.get("success") else "FAILED"
            lines = [f"**Status**: {status} | **Exit Code**: {step_log.get('exit_code')}"]

            retry_count = int(step_log.get("retry_count", 0))
            if retry_count > 0:
                lines.append(f"**Self-Healing Active**: Attempt #{retry_count + 1}")

            code = step_log.get("code", "")
            if code:
                lines.append("\n**Generated Python Code:**\n```python")
                lines.append(code)
                lines.append("```")

            stdout = step_log.get("stdout", "")
            if stdout:
                lines.append("\n**Console Output:**\n```")
                lines.append(stdout)
                lines.append("```")

            stderr = step_log.get("stderr", "")
            if stderr:
                lines.append("\n**Errors / Quality Warnings:**\n```")
                lines.append(stderr)
                lines.append("```")

            artifact_urls = step_log.get("artifact_urls", [])
            if artifact_urls:
                from urllib.parse import urlparse
                parsed = urlparse(DJANGO_API_URL)
                django_base = f"{parsed.scheme}://{parsed.netloc}"
                lines.append("\n**Generated Artifacts:**")
                for url in artifact_urls:
                    full_url = f"{django_base}{url}" if url.startswith("/") else url
                    lines.append(f"![]({full_url})")

            sub_step.output = "\n".join(lines)

    cl.user_session.set("dataset_id", result.get("dataset_id"))

    actions = [
        cl.Action(name="switch_dataset", payload={"value": "switch"}, label="Switch Dataset"),
        cl.Action(name="reset_session", payload={"value": "reset"}, label="Reset Conversation"),
    ]
    await cl.Message(content=result.get("final_answer", "No final answer returned."), actions=actions).send()
