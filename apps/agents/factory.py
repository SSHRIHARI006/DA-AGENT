import os
import time
import datetime
import threading
from django.conf import settings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from apps.agents.schemas import ExecutionPlan


def log_step(message: str):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] [FACTORY] {message}", flush=True)


class APIKeyRotator:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(APIKeyRotator, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.keys = []
        raw_keys = os.getenv("GEMINI_API_KEY") or getattr(settings, "GEMINI_API_KEY", "")
        if raw_keys:
            self.keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        self.cooldowns = {k: 0.0 for k in self.keys}
        self.current_index = 0
        self._initialized = True

    def get_key(self) -> str:
        with self._lock:
            if not self.keys:
                raise ValueError("No GEMINI_API_KEY configured.")
            
            now = time.time()
            for _ in range(len(self.keys)):
                key = self.keys[self.current_index]
                if now >= self.cooldowns[key]:
                    return key
                self.current_index = (self.current_index + 1) % len(self.keys)
            
            best_key = min(self.keys, key=lambda k: self.cooldowns[k])
            return best_key

    def mark_cooldown(self, key: str, duration: float = 60.0):
        with self._lock:
            if key in self.cooldowns:
                self.cooldowns[key] = time.time() + duration
                if self.keys and self.keys[self.current_index] == key:
                    self.current_index = (self.current_index + 1) % len(self.keys)


class HybridLLMFactory:

    @staticmethod
    def invoke_orchestrator(messages) -> ExecutionPlan:
        rotator = APIKeyRotator()
        max_attempts = max(3, len(rotator.keys))
        last_error = None
        for attempt in range(max_attempts):
            key = rotator.get_key()
            masked_key = key[:6] + "..." + key[-4:] if len(key) > 10 else "invalid_key"
            log_step(f"Attempting orchestrator call with Gemini (key: {masked_key}), attempt {attempt + 1}/{max_attempts}")
            start_t = time.time()
            try:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=key,
                    temperature=0.1,
                )
                structured_llm = llm.with_structured_output(ExecutionPlan)
                res = structured_llm.invoke(messages)
                log_step(f"Gemini orchestrator succeeded in {time.time() - start_t:.2f}s")
                return res
            except Exception as e:
                err_str = str(e)
                log_step(f"Gemini orchestrator failed in {time.time() - start_t:.2f}s: {err_str[:120]}")
                rotator.mark_cooldown(key, duration=60.0)
                last_error = e
                time.sleep(1.0)
                continue
        
        log_step("All Gemini orchestrator attempts failed or exhausted. Falling back to local Ollama (qwen2.5-coder:1.5b)")
        start_t = time.time()
        try:
            base_url = os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST")
            local_llm = ChatOllama(
                model="qwen2.5-coder:1.5b",
                temperature=0.1,
                base_url=base_url,
            )
            structured_local = local_llm.with_structured_output(ExecutionPlan)
            res = structured_local.invoke(messages)
            log_step(f"Local Ollama orchestrator succeeded in {time.time() - start_t:.2f}s")
            return res
        except Exception as local_err:
            log_step(f"Local Ollama orchestrator failed in {time.time() - start_t:.2f}s: {local_err}")
            raise last_error or local_err

    @staticmethod
    def invoke_compiler(messages) -> str:
        rotator = APIKeyRotator()
        max_attempts = max(3, len(rotator.keys))
        last_error = None
        for attempt in range(max_attempts):
            key = rotator.get_key()
            masked_key = key[:6] + "..." + key[-4:] if len(key) > 10 else "invalid_key"
            log_step(f"Attempting response synthesis with Gemini (key: {masked_key}), attempt {attempt + 1}/{max_attempts}")
            start_t = time.time()
            try:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=key,
                    temperature=0.1,
                )
                response = llm.invoke(messages)
                log_step(f"Gemini response synthesis succeeded in {time.time() - start_t:.2f}s")
                return str(response.content)
            except Exception as e:
                err_str = str(e)
                log_step(f"Gemini response synthesis failed in {time.time() - start_t:.2f}s: {err_str[:120]}")
                rotator.mark_cooldown(key, duration=60.0)
                last_error = e
                time.sleep(1.0)
                continue
        
        log_step("All Gemini response synthesis attempts failed or exhausted. Falling back to local Ollama (qwen2.5-coder:1.5b)")
        start_t = time.time()
        try:
            base_url = os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST")
            local_llm = ChatOllama(
                model="qwen2.5-coder:1.5b",
                temperature=0.1,
                base_url=base_url,
            )
            response = local_llm.invoke(messages)
            log_step(f"Local Ollama response synthesis succeeded in {time.time() - start_t:.2f}s")
            return str(response.content)
        except Exception as local_err:
            log_step(f"Local Ollama response synthesis failed in {time.time() - start_t:.2f}s: {local_err}")
            raise last_error or local_err

    @staticmethod
    def get_code_worker():
        base_url = os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST")
        return ChatOllama(
            model="qwen2.5-coder:1.5b",
            temperature=0.0,
            base_url=base_url,
        )
