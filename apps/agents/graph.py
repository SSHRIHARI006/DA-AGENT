import os
import re
import hashlib
import json
from typing import Literal

from django.conf import settings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from apps.agents.factory import HybridLLMFactory
from apps.agents.prompts.orchestrator import ORCHESTRATOR_SYSTEM_PROMPT
from apps.agents.prompts.workers import WORKER_SYSTEM_PROMPT
from apps.agents.states import GlobalState, WorkerState
from apps.sandbox.manager import SandboxManager

MAX_RETRIES_PER_TASK = 3


def generate_md5_hash(data) -> str:
	if isinstance(data, dict):
		serialized = json.dumps(data, sort_keys=True)
	else:
		serialized = str(data)
	return hashlib.md5(serialized.encode("utf-8")).hexdigest()


def _extract_user_query(messages: list[BaseMessage]) -> str:
	for message in reversed(messages):
		if isinstance(message, HumanMessage):
			return str(message.content)
	if messages:
		return str(messages[-1].content)
	return "Analyze the dataset and provide a summary."


def _sanitize_generated_code(raw_content: str) -> str:
	text = raw_content.strip()
	fenced = re.search(r"```(?:python)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
	if fenced:
		return fenced.group(1).strip()

	if text.startswith("```"):
		text = text[3:]
	if text.endswith("```"):
		text = text[:-3]
	return text.strip()


def log_node(node_name: str, message: str):
	import datetime
	print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] [GRAPH:{node_name}] {message}", flush=True)


def plan_tasks_node(state: GlobalState) -> dict:
	history_messages = list(state.get("messages", []))
	user_query = _extract_user_query(history_messages)
	log_node("plan_tasks", f"Planning tasks for user query: '{user_query}'")
	messages: list[BaseMessage] = [
		SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
		HumanMessage(
			content=(
				f"Schema:\n{state['dataset_schema']}\n\n"
				f"Active parquet file: {state['parquet_filename']}\n\n"
				f"User query: {user_query}"
			)
		),
	] + history_messages

	plan = HybridLLMFactory.invoke_orchestrator(messages)
	log_node("plan_tasks", f"Planned {len(plan.tasks)} tasks: {[t.instruction for t in plan.tasks]}")

	return {
		"execution_plan": plan.tasks,
		"current_task_index": 0,
		"completed_tasks": [],
	}


def validate_data_quality(dataset_path: str, task_instruction: str) -> str | None:
	try:
		import pandas as pd
		df = pd.read_parquet(dataset_path)
		if len(df) == 0:
			return "Validation Error: The dataset has 0 rows (empty)."
		if len(df.columns) == 0:
			return "Validation Error: The dataset has no columns."

		instruction_lower = task_instruction.lower()
		if "fill" in instruction_lower or "impute" in instruction_lower or "remove null" in instruction_lower:
			for col in df.columns:
				if col.lower() in instruction_lower:
					null_count = int(df[col].isnull().sum())
					if null_count > 0:
						return f"Validation Error: Column '{col}' still has {null_count} missing/null values, despite request to fill/impute/clean it."
		return None
	except Exception as e:
		return f"Validation Error: Failed to load or check the dataset: {str(e)}"


def execute_worker_node(state: GlobalState) -> dict:
	import time
	current_index = state["current_task_index"]
	active_task = state["execution_plan"][current_index]
	past_attempts = [
		entry
		for entry in state["completed_tasks"]
		if entry.get("task_id") == active_task.task_id
	]
	retry_count = len(past_attempts)
	log_node("execute_worker", f"Starting task {current_index + 1}/{len(state['execution_plan'])}: '{active_task.instruction}' (attempt {retry_count + 1})")

	if retry_count > 0:
		last_error = str(past_attempts[-1].get("stderr", ""))
		context_instruction = (
			f"{active_task.instruction}\n\n"
			"CRITICAL: Your previous generation failed. Fix the bug and return corrected code.\n\n"
			f"ERROR TRACEBACK:\n{last_error}"
		)
	else:
		context_instruction = active_task.instruction

	instruction_hash = generate_md5_hash(context_instruction)
	schema_hash = generate_md5_hash(state["dataset_schema"])

	if retry_count == 0:
		from apps.core.models import WorkerCache
		cache_hit = WorkerCache.objects.filter(
			task_instruction_hash=instruction_hash,
			schema_hash=schema_hash,
			exit_code=0
		).first()

		if cache_hit:
			log_node("execute_worker", f"Cache hit for task '{active_task.instruction}'. Returning cached output.")
			task_log = {
				"task_id": active_task.task_id,
				"worker_type": active_task.worker_type,
				"instruction": active_task.instruction,
				"code": cache_hit.generated_code,
				"exit_code": cache_hit.exit_code,
				"stdout": cache_hit.stdout,
				"stderr": cache_hit.stderr,
				"success": True,
				"retry_count": 0,
				"cached": True,
				"artifact_paths": [],
			}
			return {
				"completed_tasks": state["completed_tasks"] + [task_log],
			}

	worker_state: WorkerState = {
		"task_instruction": context_instruction,
		"dataset_schema": state["dataset_schema"],
		"current_code": "",
		"exit_code": -1,
		"traceback": "",
		"retry_count": retry_count,
	}

	worker_llm = HybridLLMFactory.get_code_worker()
	prompt = WORKER_SYSTEM_PROMPT.format(
		instruction=worker_state["task_instruction"],
		schema=worker_state["dataset_schema"],
	)

	log_node("execute_worker", "Invoking local code worker LLM...")
	start_llm = time.time()
	response = worker_llm.invoke(prompt)
	log_node("execute_worker", f"Code worker LLM generated response in {time.time() - start_llm:.2f}s")
	
	generated_code = _sanitize_generated_code(str(response.content))
	worker_state["current_code"] = generated_code

	sandbox = SandboxManager()
	dataset_id = state.get("dataset_id")
	if not dataset_id:
		raise ValueError("dataset_id missing from GlobalState")
	dataset_dir = os.path.join(settings.BASE_DIR, "media", dataset_id)

	log_node("execute_worker", "Spinning up Docker sandbox container...")
	start_sandbox = time.time()
	execution_result = sandbox.run_code(
		code_content=generated_code,
		dataset_dir=dataset_dir,
	)
	log_node("execute_worker", f"Docker sandbox container finished in {time.time() - start_sandbox:.2f}s (exit code: {execution_result.exit_code})")

	validation_error = None
	if execution_result.exit_code == 0:
		canonical_parquet = os.path.join(dataset_dir, "current_state.parquet")
		if os.path.exists(canonical_parquet):
			validation_error = validate_data_quality(canonical_parquet, active_task.instruction)

	if validation_error:
		log_node("execute_worker", f"Data quality validation failed: {validation_error}")
		success = False
		stderr = (execution_result.stderr or "") + "\n" + validation_error
		exit_code = 99
	else:
		success = execution_result.success
		stderr = execution_result.stderr
		exit_code = execution_result.exit_code

	worker_state["exit_code"] = exit_code
	worker_state["traceback"] = stderr

	task_log = {
		"task_id": active_task.task_id,
		"worker_type": active_task.worker_type,
		"instruction": active_task.instruction,
		"retry_count": retry_count,
		"code": generated_code,
		"exit_code": exit_code,
		"stdout": execution_result.stdout,
		"stderr": stderr,
		"success": success,
		"artifact_paths": execution_result.artifact_paths or [],
		"cached": False,
	}

	if success and retry_count == 0:
		log_node("execute_worker", "Task succeeded. Storing result in cache.")
		from apps.core.models import WorkerCache
		WorkerCache.objects.update_or_create(
			task_instruction_hash=instruction_hash,
			defaults={
				"schema_hash": schema_hash,
				"generated_code": generated_code,
				"stdout": execution_result.stdout,
				"stderr": stderr,
				"exit_code": exit_code,
			}
		)

	return {
		"completed_tasks": state["completed_tasks"] + [task_log],
	}


def validate_execution_edge(state: GlobalState) -> Literal["execute_worker", "advance_or_synthesize"]:
	current_index = state["current_task_index"]
	active_task = state["execution_plan"][current_index]
	attempts_for_task = [
		entry
		for entry in state["completed_tasks"]
		if entry.get("task_id") == active_task.task_id
	]
	if not attempts_for_task:
		return "advance_or_synthesize"

	latest_attempt = attempts_for_task[-1]
	if (not latest_attempt.get("success", False)) and len(attempts_for_task) < MAX_RETRIES_PER_TASK:
		return "execute_worker"

	return "advance_or_synthesize"


def advance_or_synthesize_node(state: GlobalState) -> dict:
	return {"current_task_index": state["current_task_index"] + 1}


def synthesize_response_node(state: GlobalState) -> dict:
	import time
	log_node("synthesize_response", "Synthesizing final response...")
	summary_prompt = (
		"You are the final response compiler. Review these execution logs from a multi-agent "
		"data analysis run against current_state.parquet and produce a concise, user-facing "
		"answer. Mention failures clearly when any task failed.\n\n"
		f"Execution logs:\n{state['completed_tasks']}"
	)

	start_compiler = time.time()
	content = HybridLLMFactory.invoke_compiler(summary_prompt)
	log_node("synthesize_response", f"Final response synthesized in {time.time() - start_compiler:.2f}s")
	return {"messages": list(state["messages"]) + [AIMessage(content=content)]}


def route_after_planning(state: GlobalState) -> Literal["execute_worker", "synthesizer"]:
	if len(state["execution_plan"]) == 0:
		return "synthesizer"
	return "execute_worker"


def route_next_task(state: GlobalState) -> Literal["execute_worker", "synthesizer"]:
	if state["current_task_index"] < len(state["execution_plan"]):
		return "execute_worker"
	return "synthesizer"


builder = StateGraph(GlobalState)
builder.add_node("plan_tasks", plan_tasks_node)
builder.add_node("execute_worker", execute_worker_node)
builder.add_node("advance_or_synthesize", advance_or_synthesize_node)
builder.add_node("synthesizer", synthesize_response_node)

builder.add_edge(START, "plan_tasks")
builder.add_conditional_edges(
	"plan_tasks",
	route_after_planning,
	{"execute_worker": "execute_worker", "synthesizer": "synthesizer"},
)
builder.add_conditional_edges(
	"execute_worker",
	validate_execution_edge,
	{"execute_worker": "execute_worker", "advance_or_synthesize": "advance_or_synthesize"},
)
builder.add_conditional_edges(
	"advance_or_synthesize",
	route_next_task,
	{"execute_worker": "execute_worker", "synthesizer": "synthesizer"},
)
builder.add_edge("synthesizer", END)

agent_brain = builder.compile()
