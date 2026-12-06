"""Dual-vLLM Server Manager and Qwen3-aware LLMClient for ares.ext.solver."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from ares.ext.llm.base import ContextLengthExceededError, LLMMessage, LLMResponse, LLMUsage

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

_CONCISE_SCHEMA_GUIDES: dict[str, str] = {
    "PlanDecision": (
        "Output ONLY ONE valid JSON object matching PlanDecision (autonomous mode: NEVER use kind='user_input'):\n"
        "{\"summary\": \"<strategy>\", \"tasks\": ["
        "{\"id\": \"t1\", \"title\": \"<short title>\", \"instructions\": \"<self-contained tool & propose/note instructions>\", "
        "\"kind\": \"work\", \"depends_on\": []}]}\n"
        "Prefer 2-3 independent parallel 'work' tasks (depends_on=[]) testing complementary hypotheses/files rather "
        "than fragile long serial dependency chains; each worker can call multiple tools and propose a candidate directly."
    ),
    "WorkerAction": (
        "Output ONLY ONE valid JSON object matching WorkerAction (autonomous mode: NEVER use action='ask_user'; "
        "emit strictly ONE JSON object per turn; "
        "NEVER fabricate placeholder numbers/tokens—if stuck or hitting a dead end, use action='escalate' or action='fail'):\n"
        "- To call a tool: {\"action\": \"tool_call\", \"summary\": \"<1 sentence>\", "
        "\"tool_call\": {\"name\": \"<tool_name>\", \"args\": {...}}}\n"
        "- To propose a solution candidate for verification (and publish a concise note): "
        "{\"action\": \"propose\", \"summary\": \"<findings>\", \"candidate\": <exact required format>, "
        "\"note\": {\"title\": \"<short>\", \"summary\": \"<exact observed facts/numbers/partners>\", \"tags\": [\"finding\"]}}\n"
        "- To escalate a dead end or discovery mid-wave to wake the replanner / parent: "
        "{\"action\": \"escalate\", \"summary\": \"<what failed or was discovered>\", "
        "\"message\": {\"to\": \"replanner\", \"kind\": \"dead_end\"|\"discovery\"|\"request_steering\", \"summary\": \"<details>\"}}\n"
        "- To publish findings without proposing yet: "
        "{\"action\": \"note_only\", \"summary\": \"<findings>\", "
        "\"note\": {\"title\": \"<short>\", \"summary\": \"<exact facts/traps from tool output>\", \"tags\": [\"finding\"]}}"
    ),
    "ReplanDecision": (
        "Output ONLY ONE valid JSON object matching ReplanDecision (autonomous mode: NEVER use action='ask_user'; "
        "contrast BestRuns vs FailingRuns and read TaskInbox; NEVER re-propose or re-test already-failed candidates):\n"
        "- To directly spot-check a file/tool yourself (up to 3 calls): "
        "{\"action\": \"tool_call\", \"summary\": \"<spot-check>\", \"tool_call\": {\"name\": \"<tool_name>\", \"args\": {...}}}\n"
        "- To prune invalidated PendingSiblings and steer active/pending ones mid-wave: "
        "{\"action\": \"steer\", \"summary\": \"<contrastive diagnosis>\", \"prune_task_ids\": [\"<id>\"], "
        "\"directives\": [{\"target_task_id\": \"<id>\", \"instruction_delta\": \"<new focus / avoid failing pattern>\"}]}\n"
        "- If grounded evidence determines the exact untested answer, propose it directly: "
        "{\"action\": \"propose\", \"summary\": \"<synthesis>\", \"candidate\": <exact required format>, \"prune_task_ids\": []}\n"
        "- Otherwise spawn 1-3 independent 'work' tasks exploring DIFFERENT untested hypotheses (plus optional prune_task_ids/directives): "
        "{\"action\": \"spawn_wave\", \"summary\": \"<post-mortem contrasting BestRuns vs FailingRuns>\", \"prune_task_ids\": [], "
        "\"tasks\": [{\"id\": \"w_t1\", \"title\": \"...\", \"instructions\": \"...\", \"kind\": \"work\", \"depends_on\": []}]}"
    ),
}


def extract_json_object(raw_text: str) -> tuple[str, str | None]:
    """Strip `<think>...</think>` blocks and extract the first balanced JSON object via raw_decode."""
    thoughts = _THINK_RE.findall(raw_text)
    reasoning = "\n\n".join(t.strip() for t in thoughts if t.strip()) or None
    visible = _THINK_RE.sub("", raw_text)
    if "<think>" in visible.lower():
        visible = _UNCLOSED_THINK_RE.sub("", visible)
    visible = visible.strip()
    if visible.startswith("```"):
        visible = re.sub(r"^```(?:json)?\s*", "", visible, flags=re.IGNORECASE)
        visible = re.sub(r"\s*```$", "", visible).strip()

    decoder = json.JSONDecoder()
    search_pos = 0
    while True:
        brace_idx = visible.find("{", search_pos)
        if brace_idx == -1:
            break
        try:
            _obj, end_offset = decoder.raw_decode(visible[brace_idx:])
            return visible[brace_idx : brace_idx + end_offset], reasoning
        except json.JSONDecodeError:
            search_pos = brace_idx + 1

    return visible, reasoning


class VLLMSolverClient:
    """Thread-safe OpenAI-compatible vLLM client implementing ``ares.ext.llm.LLMClient``."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        enable_thinking: bool = False,
        default_max_tokens: int = 1024,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/chat/completions"
        self.model = model
        self.enable_thinking = enable_thinking
        self.default_max_tokens = default_max_tokens
        self._client = httpx.Client(
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        self._lock = threading.Lock()
        self.peak_prompt_tokens = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0
        self.first_try_valid = 0
        self.context_overflows = 0

    def reset_telemetry(self) -> None:
        with self._lock:
            self.peak_prompt_tokens = 0
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0
            self.total_calls = 0
            self.first_try_valid = 0
            self.context_overflows = 0

    def snapshot_telemetry(self) -> dict[str, int]:
        with self._lock:
            return {
                "peak_prompt_tokens": self.peak_prompt_tokens,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                "llm_calls": self.total_calls,
                "first_try_valid": self.first_try_valid,
                "context_overflows": self.context_overflows,
            }

    def close(self) -> None:
        self._client.close()

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        system: str | None = None,
        response_model: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        serialized: list[dict[str, str]] = []
        if system:
            serialized.append({"role": "system", "content": system})
        for m in messages:
            serialized.append({"role": m.role, "content": m.content})

        if response_model is not None and serialized:
            cls_name = response_model.__name__
            guide = _CONCISE_SCHEMA_GUIDES.get(cls_name)
            if guide is None:
                guide = (
                    f"Respond ONLY with valid JSON matching {cls_name}: "
                    f"{json.dumps(response_model.model_json_schema(), separators=(',', ':'))}"
                )
            serialized[-1] = {
                "role": serialized[-1]["role"],
                "content": f"{serialized[-1]['content']}\n\n## OutputFormat\n{guide}",
            }

        eff_max_tok = max_tokens or self.default_max_tokens
        acc_prompt = 0
        acc_comp = 0
        acc_lat = 0.0
        cur_msgs = list(serialized)

        for attempt in range(2):
            use_thinking = self.enable_thinking if attempt == 0 else False
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": cur_msgs,
                "temperature": temperature if attempt == 0 else 0.2,
                "presence_penalty": 0.0 if attempt == 0 else 0.15,
                "max_tokens": eff_max_tok if use_thinking else min(eff_max_tok, 1024),
                "chat_template_kwargs": {"enable_thinking": use_thinking},
            }
            t0 = time.perf_counter()
            resp = self._client.post(self.endpoint, json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code in (400, 413, 422) and any(
                k in resp.text.lower() for k in ("context length", "maximum context", "too many tokens")
            ):
                with self._lock:
                    self.context_overflows += 1
                raise ContextLengthExceededError(f"Context overflow ({resp.status_code}): {resp.text[:240]}")

            resp.raise_for_status()
            body = resp.json()
            u = body.get("usage") or {}
            p_tok = int(u.get("prompt_tokens") or 0)
            c_tok = int(u.get("completion_tokens") or 0)
            acc_prompt += p_tok
            acc_comp += c_tok
            acc_lat += elapsed_ms

            with self._lock:
                self.total_calls += 1
                self.total_prompt_tokens += p_tok
                self.total_completion_tokens += c_tok
                if p_tok > self.peak_prompt_tokens:
                    self.peak_prompt_tokens = p_tok

            raw_content = str((body.get("choices") or [{}])[0].get("message", {}).get("content") or "")
            cleaned_json, reasoning = extract_json_object(raw_content)

            if response_model is None:
                return LLMResponse(
                    text=cleaned_json,
                    parsed=None,
                    reasoning=reasoning,
                    usage=LLMUsage(
                        prompt_tokens=acc_prompt,
                        completion_tokens=acc_comp,
                        total_tokens=acc_prompt + acc_comp,
                        latency_ms=round(acc_lat, 3),
                    ),
                )

            try:
                parsed = response_model.model_validate_json(cleaned_json)
                if attempt == 0:
                    with self._lock:
                        self.first_try_valid += 1
                return LLMResponse(
                    text=cleaned_json,
                    parsed=parsed,
                    reasoning=reasoning,
                    usage=LLMUsage(
                        prompt_tokens=acc_prompt,
                        completion_tokens=acc_comp,
                        total_tokens=acc_prompt + acc_comp,
                        latency_ms=round(acc_lat, 3),
                    ),
                )
            except (ValidationError, ValueError) as exc:
                if attempt == 0:
                    cur_msgs = [
                        *cur_msgs,
                        {"role": "assistant", "content": cleaned_json[-400:] if cleaned_json else raw_content[-400:]},
                        {
                            "role": "user",
                            "content": f"JSON schema validation failed ({str(exc)[:220]}). Return ONLY valid JSON.",
                        },
                    ]
                else:
                    return LLMResponse(
                        text=cleaned_json,
                        parsed=None,
                        reasoning=reasoning,
                        usage=LLMUsage(
                            prompt_tokens=acc_prompt,
                            completion_tokens=acc_comp,
                            total_tokens=acc_prompt + acc_comp,
                            latency_ms=round(acc_lat, 3),
                        ),
                    )

        raise RuntimeError("Unreachable VLLMSolverClient exit")


def _query_gpu_used_mib() -> int:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(proc.stdout.strip().splitlines()[0].strip())
    except (IndexError, ValueError):
        return 0


class SingleVLLMProcess:
    """Lifecycle wrapper for one ``vllm serve`` instance."""

    def __init__(
        self,
        *,
        vllm_bin: Path,
        model_id: str,
        served_name: str,
        port: int,
        gpu_mem_util: float,
        max_model_len: int,
        quantization: str | None,
        log_path: Path,
    ) -> None:
        self.vllm_bin = vllm_bin
        self.model_id = model_id
        self.served_name = served_name
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.gpu_mem_util = gpu_mem_util
        self.max_model_len = max_model_len
        self.quantization = quantization
        self.log_path = log_path
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.vllm_bin),
            "serve",
            self.model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--served-model-name",
            self.served_name,
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_mem_util),
            "--disable-log-requests",
        ]
        if self.quantization:
            cmd.extend(["--quantization", self.quantization, "--dtype", "half"])
        else:
            cmd.extend(["--dtype", "bfloat16"])

        env = dict(os.environ)
        env["VLLM_USE_V1"] = "0"
        log_f = self.log_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid,
            env=env,
        )

        deadline = time.time() + 240.0
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = self.log_path.read_text(encoding="utf-8")[-2500:]
                raise RuntimeError(f"vLLM ({self.served_name}) exited early:\n{tail}")
            try:
                r = httpx.get(f"{self.base_url}/models", timeout=2.0)
                if r.status_code == 200:
                    ids = {m["id"] for m in r.json().get("data", [])}
                    if self.served_name in ids:
                        return
            except httpx.HTTPError:
                pass
            time.sleep(1.5)
        self.stop()
        raise TimeoutError(f"Timed out waiting for vLLM ({self.served_name}) at {self.base_url}")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self._proc.wait(timeout=10.0)
        self._proc = None


class DualVLLMManager:
    """Simultaneously serves Planner (Qwen3-32B-AWQ) and Worker (Qwen3-4B) on 1x 46GB L40S."""

    def __init__(
        self,
        *,
        python_bin: Path,
        log_dir: Path,
        planner_model: str = "Qwen/Qwen3-32B-AWQ",
        worker_model: str = "Qwen/Qwen3-4B",
        planner_port: int = 8765,
        worker_port: int = 8766,
    ) -> None:
        vllm_bin = python_bin.parent / "vllm"
        self.planner = SingleVLLMProcess(
            vllm_bin=vllm_bin,
            model_id=planner_model,
            served_name="planner32b",
            port=planner_port,
            gpu_mem_util=0.58,
            max_model_len=12288,
            quantization="awq_marlin" if "AWQ" in planner_model else None,
            log_path=log_dir / "vllm_planner32b.log",
        )
        self.worker = SingleVLLMProcess(
            vllm_bin=vllm_bin,
            model_id=worker_model,
            served_name="worker4b",
            port=worker_port,
            gpu_mem_util=0.27,
            max_model_len=12288,
            quantization=None,
            log_path=log_dir / "vllm_worker4b.log",
        )

    def start_both(self) -> None:
        self.stop_all()
        print("[vLLM] Starting Planner server (Qwen3-32B-AWQ on port 8765)...", flush=True)
        self.planner.start()
        print(f"[vLLM] Planner ready ({_query_gpu_used_mib()} MiB used). Starting Worker server (Qwen3-4B on port 8766)...", flush=True)
        self.worker.start()
        print(f"[vLLM] Dual servers ready ({_query_gpu_used_mib()} MiB / 46068 MiB used).", flush=True)

    def stop_all(self) -> None:
        self.worker.stop()
        self.planner.stop()
        for i in range(80):
            if _query_gpu_used_mib() < 800:
                return
            if i == 25:
                subprocess.run(["pkill", "-9", "-f", "vllm|multiprocessing.spawn"], check=False)
            time.sleep(0.5)
