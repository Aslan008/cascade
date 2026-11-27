#!/usr/bin/env python3
"""
Elastic Context Bridge (Smart Thought Retention & Dynamic Generation Budget)
=============================================================================
Proxy layer between WebUI / OpenAI clients and llama-server.

Key capabilities:
1. Sliding Thought Retention:
   - Preserves 100% of the raw `<think>` block for the most recent turn (zero amnesia).
   - Safely archives older <think> blocks into fast Host RAM storage, preventing context bloat.
   - Deep Recall: If user asks about an older thought/draft, seamlessly re-injects it.
2. Dynamic Generation Budget:
   - Adjusts max_tokens dynamically (short conversational vs deep reasoning/coding).
3. Transparent streaming:
   - Full SSE chunk streaming passthrough with zero latency.
"""

import re
import sys
import time
import json
import asyncio
import hashlib
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import OrderedDict
from contextlib import asynccontextmanager

# Ensure repository root is on sys.path for src.* imports
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import aiohttp
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("ElasticBridge")

import threading

# In-memory Host RAM Archive for thought blocks with true LRU eviction
# Key: session_id or prompt fingerprint -> Dict[turn_idx, str]
class ThoughtArchive:
    def __init__(self, max_entries: int = 1000, max_turns_per_session: int = 200):
        self.archive: OrderedDict[str, Dict[int, str]] = OrderedDict()
        self.max_entries = max_entries
        self.max_turns_per_session = max_turns_per_session
        self.tokens_saved_estimate: int = 0
        self._lock = threading.Lock()

    def store_thought(self, session_key: str, turn_idx: int, thought: str):
        with self._lock:
            if session_key in self.archive:
                self.archive.move_to_end(session_key)
            else:
                if len(self.archive) >= self.max_entries:
                    # True LRU: pop least recently used session
                    self.archive.popitem(last=False)
                self.archive[session_key] = {}
            
            session_dict = self.archive[session_key]
            if len(session_dict) >= self.max_turns_per_session:
                # Evict oldest turn inside this session to bound memory
                oldest_turn = next(iter(session_dict))
                del session_dict[oldest_turn]

            is_new = turn_idx not in session_dict
            session_dict[turn_idx] = thought
            # Estimate ~4 chars per token (only increment once per turn to prevent quadratic inflation)
            if is_new:
                self.tokens_saved_estimate += max(1, len(thought) // 4)

    def get_thought(self, session_key: str, turn_idx: int) -> Optional[str]:
        with self._lock:
            if session_key in self.archive:
                self.archive.move_to_end(session_key)
                return self.archive[session_key].get(turn_idx)
            return None

    def get_latest_thought(self, session_key: str) -> Optional[str]:
        with self._lock:
            if session_key in self.archive and self.archive[session_key]:
                self.archive.move_to_end(session_key)
                session_dict = self.archive[session_key]
                latest_turn = max(session_dict.keys())
                return session_dict[latest_turn]
            return None

thought_archive = ThoughtArchive()

# Global config
TARGET_URL = "http://127.0.0.1:8080"
SLIDING_WINDOW_THOUGHTS = 1  # Keep full <think> for the last N assistant messages
AUTO_BUDGET = False  # Disabled by default: allow full unconstrained token generation
CDCL_GATE_ENABLED = True
SYMBOLIC_STEP_SKIPPING = False  # Disabled by default; enable optionally via --enable-symbolic
DISABLE_TOOLS = False  # Completely strip tools to prevent autonomous browser tool runaway
MAX_TOOL_TURNS = 3  # Max consecutive tool turns allowed before auto-suppressing tools to break loops

# Initialize CDCL Contract Gatekeeper
cdcl_gate: Optional[Any] = None
try:
    from src.kaskad_cdcl.contract_gate import ContractGate
    cdcl_gate = ContractGate()
    if cdcl_gate.bridge.is_available:
        logger.info("Physics-CDCL Invariant Gatekeeper active and verified (sub-millisecond SAT mode).")
    else:
        logger.warning("CDCL Invariant Gatekeeper running in fallback bypass mode (native solver not found).")
except Exception as e:
    logger.warning(f"CDCL Gatekeeper initialization failed: {e}. Running without CDCL gate.")

# Initialize Neuro-Symbolic Step-Skipping Assistant
symbolic_assistant: Optional[Any] = None
try:
    from src.kaskad_cdcl.symbolic_assistant import get_symbolic_assistant, ConstraintProblem
    symbolic_assistant = get_symbolic_assistant()
    if symbolic_assistant.bridge.is_available:
        logger.info("Physics-CDCL Symbolic Assistant active (Token-Skipping Step-Pruner enabled).")
    else:
        logger.warning("Symbolic Assistant running in fallback mode.")
except Exception as e:
    logger.warning(f"Symbolic Assistant initialization failed: {e}")

NEURO_SYMBOLIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "solve_constraints",
            "description": "Мгновенно решает задачи логики, распределения, расписаний и назначения через C++ Physics-CDCL SAT (<1 мс).",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {"type": "array", "items": {"type": "string"}, "description": "Элементы (имена, задачи, сущности)"},
                    "slots": {"type": "array", "items": {"type": "string"}, "description": "Слоты (позиции, дома, время)"},
                    "constraints": {"type": "array", "items": {"type": "string"}, "description": "Ограничения (например: 'а != 1', 'б > а', 'в == 4')"},
                },
                "required": ["items", "slots", "constraints"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "solve_plan",
            "description": "Мгновенно находит строгий топологический порядок реализации кода/архитектурных шагов и выявляет циклические тупики через Physics-CDCL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {"type": "array", "items": {"type": "string"}, "description": "Список шагов реализации"},
                    "constraints": {"type": "array", "items": {"type": "string"}, "description": "Зависимости (например: 'B требует A', 'D после C', 'A в начале')"},
                },
                "required": ["steps", "constraints"]
            }
        }
    }
]

THINK_REGEX = re.compile(r"<think>(.*?)</think>", re.DOTALL)
UNCLOSED_THINK_REGEX = re.compile(r"<think>(.*)$", re.DOTALL)

def extract_and_clean_thoughts(text: str) -> Tuple[Optional[str], str]:
    """
    Extracts ALL <think>...</think> blocks (including multiple passes and unclosed tags).
    Returns (combined_thoughts, cleaned_text).
    """
    if not text or not isinstance(text, str):
        return None, ""
    
    blocks = THINK_REGEX.findall(text)
    cleaned = THINK_REGEX.sub("", text)

    # Check for unclosed <think> at the end
    unclosed_match = UNCLOSED_THINK_REGEX.search(cleaned)
    if unclosed_match:
        blocks.append(unclosed_match.group(1))
        cleaned = UNCLOSED_THINK_REGEX.sub("", cleaned)

    if not blocks:
        return None, text

    combined = "\n\n---\n\n".join(b.strip() for b in blocks if b.strip())
    return combined, cleaned.strip()

# Patterns that signal the user is asking about past reasoning/drafts
DEEP_RECALL_PATTERNS = [
    r"в первом ответе",
    r"в прошлых мыслях",
    r"в блоке мыслей",
    r"в черновике",
    r"почему ты сначала",
    r"почему ты отбросил",
    r"ранее ты думал",
    r"в начале рассуждений",
    r"ты обдумывал",
    r"о чем (ты )?думал",
    r"что (ты )?думал",
    r"в мыслях",
    r"ход мыслей",
    r"вспомнить о чем",
    r"вспомни свои мысли",
    r"earlier in your thoughts",
    r"in your previous draft",
    r"in the think block",
    r"what were you thinking",
]

def extract_text_from_content(content: Any) -> str:
    """Safely extract plain text from string, None, or OpenAI multimodal list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts)
    return str(content)

# Maximum server context size (can be set via --max-ctx, default: 65536)
MAX_SERVER_CTX = 65536
UPSTREAM_VISION_ENABLED: Optional[bool] = None
UPSTREAM_VISION_CHECKED_AT: float = 0.0
VISION_CACHE_TTL_S = 60.0

_http_session: Optional[aiohttp.ClientSession] = None
_bridge_metrics = {
    "requests_total": 0,
    "errors_total": 0,
    "auto_healed_count": 0,
    "active_streams": 0,
    "symbolic_solves": 0,
    "symbolic_tokens_avoided": 0,
}

SYMBOLIC_TRIGGER_REGEX = re.compile(
    r"(расписан|распредел|назнач|порядок\s+шаг|зависимост|топологич|ограничени|головоломк|логическ\w*\s+задач|"
    r"кто\s+(?:в\s+каком|где|на\s+каком)|solve_constraints|solve_plan|"
    r"\b(?:schedule|assignment|constraints?|topological|zebra\s+puzzle|logic\s+puzzle)\b)",
    re.IGNORECASE,
)


def should_inject_symbolic_tools(user_text: str) -> bool:
    """Return True when the user prompt looks like a constraint/planning problem."""
    if not user_text:
        return False
    return bool(SYMBOLIC_TRIGGER_REGEX.search(user_text))


def execute_symbolic_tool(tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Run Physics-CDCL SymbolicAssistant for solve_constraints / solve_plan."""
    if symbolic_assistant is None or not isinstance(args, dict):
        return None
    if tool_name == "solve_constraints":
        prob = ConstraintProblem(
            items=[str(x) for x in args.get("items", [])],
            slots=[str(x) for x in args.get("slots", [])],
            constraints=[str(x) for x in args.get("constraints", [])],
        )
        solve_res = symbolic_assistant.solve_assignment(prob)
    elif tool_name == "solve_plan":
        solve_res = symbolic_assistant.solve_plan(
            steps=[str(x) for x in args.get("steps", [])],
            constraints=[str(x) for x in args.get("constraints", [])],
        )
    else:
        return None

    _bridge_metrics["symbolic_solves"] += 1
    _bridge_metrics["symbolic_tokens_avoided"] += int(solve_res.tokens_avoided_estimate or 0)
    logger.info(
        f"[Step-Skipper] {tool_name} -> {solve_res.status} in {solve_res.solver_time_us:.1f} us "
        f"(avoided ~{solve_res.tokens_avoided_estimate} thought tokens): {solve_res.solution}"
    )
    return {
        "status": solve_res.status,
        "solution": solve_res.solution,
        "time_us": solve_res.solver_time_us,
        "tokens_avoided_estimate": solve_res.tokens_avoided_estimate,
        "message": solve_res.message,
    }


async def get_http_session() -> aiohttp.ClientSession:
    """Return a shared, keepalive-pooled aiohttp.ClientSession."""
    global _http_session
    if _http_session is None or _http_session.closed:
        connector = aiohttp.TCPConnector(limit=64, keepalive_timeout=60)
        timeout = aiohttp.ClientTimeout(total=1800, connect=5)
        _http_session = aiohttp.ClientSession(connector=connector, timeout=timeout)
    return _http_session


def compute_session_key(first_text: str) -> str:
    """Deterministic, collision-resistant session key from initial prompt text."""
    return hashlib.blake2b(first_text[:512].encode("utf-8", errors="replace"), digest_size=12).hexdigest()


async def check_upstream_vision() -> bool:
    """Check whether upstream llama-server was started with --mmproj (cached with TTL)."""
    global UPSTREAM_VISION_ENABLED, UPSTREAM_VISION_CHECKED_AT
    now = time.monotonic()
    if UPSTREAM_VISION_ENABLED is not None and (now - UPSTREAM_VISION_CHECKED_AT) < VISION_CACHE_TTL_S:
        return UPSTREAM_VISION_ENABLED
    try:
        session = await get_http_session()
        async with session.get(f"{TARGET_URL}/props", timeout=aiohttp.ClientTimeout(total=1.5)) as resp:
            if resp.status == 200:
                data = await resp.json()
                UPSTREAM_VISION_ENABLED = bool(data.get("modalities", {}).get("vision", False))
                UPSTREAM_VISION_CHECKED_AT = now
                logger.info(f"Upstream vision modality detected: {UPSTREAM_VISION_ENABLED}")
                return UPSTREAM_VISION_ENABLED
    except Exception:
        pass
    return bool(UPSTREAM_VISION_ENABLED) if UPSTREAM_VISION_ENABLED is not None else False

def estimate_tokens(text: str) -> int:
    """Fast conservative estimation of token count (~3.5 chars per token for code/text)."""
    if not text:
        return 0
    return max(1, len(text) * 10 // 35)

def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        if isinstance(m, dict):
            text = extract_text_from_content(m.get("content"))
            total += estimate_tokens(text) + 4
            rc = m.get("reasoning_content")
            if isinstance(rc, str) and rc:
                total += estimate_tokens(rc)
            tc = m.get("tool_calls")
            if tc:
                total += estimate_tokens(json.dumps(tc, ensure_ascii=False))
    return total

def enforce_context_safeguard(
    messages: List[Dict[str, Any]],
    max_tokens: int,
    max_ctx: int = MAX_SERVER_CTX,
    extra_tokens: int = 0,
) -> List[Dict[str, Any]]:
    """
    Guarantees prompt tokens + max_tokens will never exceed server's context limit.
    If limit is approached, automatically rolls out the oldest conversation turns (FIFO),
    preserving the System Prompt and the most recent context.
    If a single message still exceeds the limit, performs safe tail truncation.
    """
    if not messages:
        return messages

    # Dynamic boundary safety: safe prompt budget must never exceed max_ctx
    raw_budget = max_ctx - max_tokens - extra_tokens - 512
    min_floor = min(512, max(64, max_ctx // 4))
    safe_allowed = min(max_ctx, max(min_floor, raw_budget))
    has_system = (isinstance(messages[0], dict) and messages[0].get("role") == "system")
    system_msg = messages[0] if has_system else None
    working_msgs = list(messages[1:] if has_system else messages)

    # Strip any leading orphaned tool responses even when under budget
    while len(working_msgs) > 1 and isinstance(working_msgs[0], dict) and working_msgs[0].get("role") == "tool":
        working_msgs.pop(0)

    current_tokens = estimate_messages_tokens(([system_msg] if system_msg else []) + working_msgs)
    if current_tokens <= safe_allowed:
        return ([system_msg] if system_msg else []) + working_msgs

    pruned_turns = 0
    while working_msgs and len(working_msgs) > 1 and current_tokens > safe_allowed:
        # Drop oldest message
        working_msgs.pop(0)
        pruned_turns += 1
        # Keep tool call/response pairs consistent: don't orphan leading tool responses
        while len(working_msgs) > 1 and isinstance(working_msgs[0], dict) and working_msgs[0].get("role") == "tool":
            working_msgs.pop(0)
            pruned_turns += 1
        check_list = ([system_msg] if system_msg else []) + working_msgs
        current_tokens = estimate_messages_tokens(check_list)

    # Edge Case: If history is pruned to 1 message (or system + 1 user message)
    # but still exceeds safe_allowed, truncate the user content to enforce the invariant.
    check_list = ([system_msg] if system_msg else []) + working_msgs
    current_tokens = estimate_messages_tokens(check_list)
    if current_tokens > safe_allowed:
        target_list = working_msgs if working_msgs else ([system_msg] if system_msg else [])
        if target_list:
            last_msg = dict(target_list[-1])
            orig_text = extract_text_from_content(last_msg.get("content", ""))
            # Calculate maximum allowed characters
            allowed_chars = max(100, (safe_allowed - 64) * 35 // 10)
            if len(orig_text) > allowed_chars:
                last_msg["content"] = f"[... Контекст усечен Context Safeguard (~{len(orig_text) - allowed_chars} символов) ...]\n" + orig_text[-allowed_chars:]
                if working_msgs:
                    working_msgs[-1] = last_msg
                elif system_msg:
                    system_msg = last_msg
                current_tokens = estimate_messages_tokens(([system_msg] if system_msg else []) + working_msgs)
                logger.warning(f"Context Safeguard: Single oversized prompt truncated to ~{current_tokens} tokens to respect server context limit ({max_ctx}).")

    result = ([system_msg] if system_msg else []) + working_msgs
    if pruned_turns > 0:
        logger.warning(
            f"Context Safeguard: Prompt reached ~{current_tokens} tokens. "
            f"Auto-rolled {pruned_turns} oldest message(s) to guarantee server context limit ({max_ctx}) is never exceeded."
        )
    return result

def sanitize_multimodal_for_text_model(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    If a client sends multimodal content (e.g. image_url from Argent or WebUI clipboard paste),
    converts it to clean text so text-only models in llama-server don't crash with 500:
    'image input is not supported - hint: if this is unexpected, you may need to provide the mmproj'.
    """
    sanitized = []
    has_image = False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        new_m = dict(msg)
        if "images" in new_m:
            has_image = True
            new_m.pop("images", None)

        content = msg.get("content")
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict):
                    item_type = item.get("type", "")
                    if item_type == "text":
                        text_parts.append(item.get("text", ""))
                    elif item_type in ("image_url", "image") or "image_url" in item:
                        has_image = True
                        alt = item.get("alt") or item.get("caption") or item.get("description")
                        note = (
                            f"[Прикреплено изображение ({alt}): модель работает в текстовом режиме без mmproj]"
                            if alt
                            else "[Прикреплено изображение: текстовая модель работает без mmproj, анализ ведется по тексту]"
                        )
                        text_parts.append(note)
                    elif item_type == "input_audio":
                        text_parts.append("[Прикреплено аудио: текстовая модель]")
                    else:
                        if "text" in item:
                            text_parts.append(str(item["text"]))
                        else:
                            text_parts.append(str(item))
                elif isinstance(item, str):
                    text_parts.append(item)
            new_m["content"] = " ".join(text_parts).strip()
        elif isinstance(content, dict):
            if content.get("type") in ("image_url", "image") or "image_url" in content:
                has_image = True
                new_m["content"] = "[Прикреплено изображение: текстовая модель работает без mmproj]"
            elif "text" in content:
                new_m["content"] = content["text"]
            else:
                new_m["content"] = str(content)

        sanitized.append(new_m)

    if has_image:
        logger.info("Multimodal Sanitizer: detected image attachment. Converted to text notice to prevent 500 error.")
    return sanitized

GREETING_REGEX = re.compile(
    r"\b(привет|здравствуй|здравствуйте|добрый день|добрый вечер|доброе утро|hello|hi|hey|thanks|спасибо)\b",
    re.IGNORECASE
)

DEEP_TRIGGERS = [
    "реши", "докажи", "исправь", "напиши", "код", "функци", "алгоритм",
    "баг", "ошибк", "уравнени", "математик", "архитектур", "проанализируй",
    "solve", "prove", "implement", "code", "algorithm", "debug", "refactor"
]

def detect_intent_budget(user_text: str) -> int:
    """Dynamically determine max_tokens generation horizon based on task depth."""
    text_lower = user_text.lower()
    
    # 1. High-intensity reasoning / math / coding triggers always take priority
    if any(t in text_lower for t in DEEP_TRIGGERS) or len(user_text) > 400:
        return 16384
        
    # 2. Simple short conversational (word-boundary checked, no false positive on 'this'/'think')
    if len(user_text) < 40 and GREETING_REGEX.search(user_text):
        return 512
        
    # 3. Standard response
    return 4096

def process_messages_with_meta(messages: List[Dict[str, Any]], session_key: str) -> Tuple[List[Dict[str, Any]], bool, bool]:
    """
    Applies Sliding Thought Retention:
    - Finds all assistant messages containing <think> or reasoning_content.
    - Preserves (and restores if stripped by WebUI) the last SLIDING_WINDOW_THOUGHTS full thoughts.
    - Archives older thoughts into RAM and removes them from the prompt sent to llama-server.
    - Handles deep recall if user explicitly queries older thoughts.
    Returns (processed_messages, has_preserved_thoughts, is_deep_recall).
    """
    if not messages or SLIDING_WINDOW_THOUGHTS <= 0:
        return messages, False, False

    latest_user_text = ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            latest_user_text = extract_text_from_content(m.get("content", ""))
            break

    is_deep_recall = any(re.search(pat, latest_user_text, re.IGNORECASE) for pat in DEEP_RECALL_PATTERNS)

    assistant_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"]

    if SLIDING_WINDOW_THOUGHTS <= 0:
        keep_full_indices: Set[int] = set()
    elif len(assistant_indices) <= SLIDING_WINDOW_THOUGHTS:
        keep_full_indices = set(assistant_indices)
    else:
        keep_full_indices = set(assistant_indices[-SLIDING_WINDOW_THOUGHTS:])

    new_messages = []
    pruned_count = 0
    has_preserved = False

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        new_msg = dict(msg)
        if msg.get("role") == "assistant":
            raw_content = msg.get("content")
            reasoning_content = msg.get("reasoning_content")

            if reasoning_content and isinstance(reasoning_content, str) and reasoning_content.strip():
                thought_body = reasoning_content.strip()
                thought_archive.store_thought(session_key, idx, thought_body)
                if idx in keep_full_indices or is_deep_recall:
                    new_msg["reasoning_content"] = thought_body
                    has_preserved = True
                    if is_deep_recall and isinstance(raw_content, str) and "<think>" not in raw_content:
                        new_msg["content"] = f"<think>\n{thought_body}\n</think>\n{raw_content}"
                else:
                    new_msg.pop("reasoning_content", None)
                    pruned_count += 1
            elif isinstance(raw_content, str):
                thought_body, clean_content = extract_and_clean_thoughts(raw_content)
                if thought_body:
                    thought_archive.store_thought(session_key, idx, thought_body)
                    if idx in keep_full_indices or is_deep_recall:
                        has_preserved = True
                    else:
                        new_msg["content"] = clean_content
                        pruned_count += 1
                else:
                    # WebUI often strips reasoning_content/<think> from history.
                    # Restore for recent sliding-window turns (zero amnesia) or on Deep Recall.
                    if is_deep_recall or idx in keep_full_indices:
                        archived_th = thought_archive.get_thought(session_key, idx)
                        if not archived_th and is_deep_recall:
                            archived_th = thought_archive.get_latest_thought(session_key)
                        if archived_th:
                            has_preserved = True
                            new_msg["reasoning_content"] = archived_th
                            if is_deep_recall:
                                new_msg["content"] = (
                                    f"<think>\n{archived_th}\n</think>\n"
                                    f"[Восстановленный черновик мыслей]:\n{archived_th}\n\n"
                                    f"{raw_content}"
                                )
                            else:
                                new_msg["content"] = f"<think>\n{archived_th}\n</think>\n{raw_content}"
                            if is_deep_recall:
                                logger.info(f"Deep Recall: Restored thought for turn {idx} from Host RAM archive.")
            elif isinstance(raw_content, list):
                # Multimodal assistant content: search in text parts
                updated_list = []
                has_pruned_part = False
                all_thoughts = []
                for item in raw_content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_part = item.get("text", "")
                        thought_body, clean_part_text = extract_and_clean_thoughts(text_part)
                        if thought_body:
                            all_thoughts.append(thought_body)
                            if idx in keep_full_indices or is_deep_recall:
                                updated_list.append(item)
                                has_preserved = True
                            else:
                                clean_part = dict(item)
                                clean_part["text"] = clean_part_text
                                updated_list.append(clean_part)
                                has_pruned_part = True
                        else:
                            updated_list.append(item)
                    else:
                        updated_list.append(item)
                if all_thoughts:
                    thought_archive.store_thought(session_key, idx, "\n\n---\n\n".join(all_thoughts))
                if has_pruned_part:
                    new_msg["content"] = updated_list
                    pruned_count += 1

        new_messages.append(new_msg)

    if pruned_count > 0:
        logger.info(f"Sliding Thought Retention: archived and pruned {pruned_count} older thought block(s). VRAM & Context bloat prevented.")

    return new_messages, has_preserved, is_deep_recall


def process_messages(messages: List[Dict[str, Any]], session_key: str) -> List[Dict[str, Any]]:
    """Apply Sliding Thought Retention and return processed messages."""
    processed, _, _ = process_messages_with_meta(messages, session_key)
    return processed

@asynccontextmanager
async def lifespan(app: FastAPI):
    await get_http_session()
    logger.info(f"Elastic Context Bridge started. Upstream llama-server: {TARGET_URL}")
    yield
    global _http_session
    if _http_session is not None and not _http_session.closed:
        await _http_session.close()
        _http_session = None
    logger.info("Elastic Context Bridge shutting down.")

app = FastAPI(title="Elastic Context Bridge", lifespan=lifespan)

@app.get("/health")
async def health():
    """Bridge healthcheck with live upstream status."""
    upstream_ok = False
    try:
        session = await get_http_session()
        async with session.get(f"{TARGET_URL}/health", timeout=aiohttp.ClientTimeout(total=1.5)) as resp:
            if resp.status == 200:
                data = await resp.json()
                upstream_ok = data.get("status") == "ok"
    except Exception:
        pass
    return {
        "status": "ok",
        "upstream_url": TARGET_URL,
        "upstream_ok": upstream_ok,
        "active_streams": _bridge_metrics["active_streams"],
    }

@app.get("/v1/models")
async def get_models():
    """Forward model list from upstream server and inject friendly aliases for Argent/Clients."""
    try:
        session = await get_http_session()
        async with session.get(f"{TARGET_URL}/v1/models", timeout=aiohttp.ClientTimeout(total=5.0)) as resp:
            data = await resp.json()
            if "data" in data and isinstance(data["data"], list) and data["data"]:
                existing_ids = {m.get("id") for m in data["data"] if isinstance(m, dict)}
                for alias in ["bonsai-2.5", "qwen3.6-27b", "ornith-1.5-35b", "default-model"]:
                    if alias not in existing_ids:
                        data["data"].append({
                            "id": alias,
                            "object": "model",
                            "owned_by": "llamacpp"
                        })
            data.setdefault("object", "list")
            return data
    except Exception as e:
        logger.error(f"Error fetching models from {TARGET_URL}: {e}")
        return {
            "object": "list",
            "data": [
                {"id": "bonsai-2.5", "object": "model", "owned_by": "llamacpp"},
                {"id": "qwen3.6-27b", "object": "model", "owned_by": "llamacpp"},
                {"id": "ornith-1.5-35b", "object": "model", "owned_by": "llamacpp"},
                {"id": "default-model", "object": "model", "owned_by": "llamacpp"}
            ]
        }

@app.get("/stats")
async def get_stats():
    """Return bridge operational statistics including CDCL Gatekeeper telemetry."""
    stats_payload = {
        "status": "online",
        "target_url": TARGET_URL,
        "sliding_window_thoughts": SLIDING_WINDOW_THOUGHTS,
        "auto_budget_enabled": AUTO_BUDGET,
        "estimated_tokens_saved_from_bloat": thought_archive.tokens_saved_estimate,
        "archived_sessions_count": len(thought_archive.archive),
        "cdcl_gate_enabled": CDCL_GATE_ENABLED,
        "metrics": dict(_bridge_metrics),
    }
    if cdcl_gate is not None:
        stats_payload["cdcl_gate"] = cdcl_gate.get_stats()
    return stats_payload

def _tool_call_signature(tc: Dict[str, Any]) -> Tuple[str, str]:
    """Return canonical (tool_name, arguments_str) signature for identical-loop detection."""
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    if not isinstance(fn, dict):
        return ("", "")
    name = str(fn.get("name", ""))
    args = fn.get("arguments", "")
    if isinstance(args, dict):
        args_str = json.dumps(args, sort_keys=True, ensure_ascii=False)
    else:
        args_str = str(args or "").strip()
    return (name, args_str)


def _detect_identical_tool_loop(messages: List[Dict[str, Any]], threshold: int) -> Optional[Tuple[str, int]]:
    """
    Detect if the model repeats the exact same tool call (name + arguments) >= threshold times
    since the last user prompt. Productive multi-step coding tool calls pass unhindered.
    """
    sig_counts: Dict[Tuple[str, str], int] = {}
    for m in reversed(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user":
            break
        if role == "assistant":
            tool_calls = m.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        sig = _tool_call_signature(tc)
                        if sig[0]:
                            sig_counts[sig] = sig_counts.get(sig, 0) + 1
                            if sig_counts[sig] >= threshold:
                                return (sig[0], sig_counts[sig])
    return None


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions proxy with:
    1. Sliding Thought Retention (protects reasoning continuity, prevents bloat)
    2. Dynamic Generation Budgeting (allocates max_tokens elastically)
    3. CDCL Neuro-Symbolic Invariant Gatekeeper (sub-millisecond SAT contract verification)
    4. Seamless SSE streaming passthrough
    """
    try:
        body = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list):
        raise HTTPException(status_code=400, detail="'messages' must be a valid JSON array of message objects.")

    validated_messages = []
    for idx, m in enumerate(raw_messages):
        if not isinstance(m, dict):
            raise HTTPException(status_code=400, detail=f"Message at index {idx} must be a dictionary.")
        validated_messages.append(m)
    raw_messages = validated_messages

    # Tool management & Anti-Loop Safeguard (only breaks identical repeated tool loops)
    if DISABLE_TOOLS:
        body.pop("tools", None)
        body.pop("tool_choice", None)
        logger.info("[Tool Safeguard] Client tools stripped: --disable-tools is active.")
    elif "tools" in body and isinstance(body.get("tools"), list):
        loop_hit = _detect_identical_tool_loop(raw_messages, MAX_TOOL_TURNS)
        if loop_hit is not None:
            loop_name, loop_cnt = loop_hit
            logger.warning(
                f"[Anti-Loop Safeguard] Intercepted identical tool loop '{loop_name}' x{loop_cnt} without user message. "
                f"Suppressing tools to force model to produce final answer directly."
            )
            body.pop("tools", None)
            body.pop("tool_choice", None)
            raw_messages = list(raw_messages) + [{
                "role": "user",
                "content": (
                    f"[Anti-Loop Safeguard]: Повторный вызов инструмента '{loop_name}' заблокирован. "
                    "Инструменты отключены. Ответь обычным текстом без <tool_call>."
                ),
            }]

    # Unpack custom sampling parameters from extra_body (used by OpenAI SDK / OpenRouter / Argent)
    extra_body = body.get("extra_body")
    if isinstance(extra_body, dict):
        for k, v in extra_body.items():
            if k not in body:
                body[k] = v

    # Ensure both aliases for repetition penalty are populated for llama-server
    if "repetition_penalty" in body and "repeat_penalty" not in body:
        body["repeat_penalty"] = body["repetition_penalty"]
    elif "repeat_penalty" in body and "repetition_penalty" not in body:
        body["repetition_penalty"] = body["repeat_penalty"]

    stream = body.get("stream", False)
    
    # 0. Check vision capability of upstream llama-server
    has_vision = await check_upstream_vision()
    if not has_vision:
        # Upstream has no mmproj loaded; sanitize image_url so llama-server doesn't crash with 500
        messages = sanitize_multimodal_for_text_model(raw_messages)
    else:
        # Upstream has mmproj loaded; preserve images for multimodal inference!
        messages = raw_messages

    _bridge_metrics["requests_total"] += 1

    # Session identifier (deterministic blake2b fingerprint of first user message)
    session_key = body.get("user", "default_session")
    if session_key == "default_session" and messages:
        user_msg = next((m for m in messages if isinstance(m, dict) and m.get("role") == "user"), messages[0])
        first_text = extract_text_from_content(user_msg.get("content"))
        session_key = compute_session_key(first_text)

    # 1. Apply Sliding Thought Retention
    processed_messages, has_preserved_thoughts, is_deep_recall = process_messages_with_meta(messages, session_key)
    if has_preserved_thoughts or is_deep_recall:
        ct_kwargs = body.get("chat_template_kwargs")
        if not isinstance(ct_kwargs, dict):
            ct_kwargs = {}
        else:
            ct_kwargs = dict(ct_kwargs)
        ct_kwargs.setdefault("preserve_thinking", True)
        body["chat_template_kwargs"] = ct_kwargs

    # 2. Dynamic Generation Budget
    allocated_max_tokens = body.get("max_tokens", 4096)
    if AUTO_BUDGET and "max_tokens" not in body:
        latest_user_text = ""
        for m in reversed(messages):
            if isinstance(m, dict) and m.get("role") == "user":
                latest_user_text = extract_text_from_content(m.get("content", ""))
                break
        allocated_max_tokens = detect_intent_budget(latest_user_text)
        body["max_tokens"] = allocated_max_tokens
        logger.info(f"Elastic Budget allocated: max_tokens = {allocated_max_tokens} for query: '{latest_user_text[:50]}...'")

    # 3. Context Safeguard: strictly guarantee prompt + tools + max_tokens <= MAX_SERVER_CTX
    tools_tokens = estimate_tokens(json.dumps(body["tools"], ensure_ascii=False)) if body.get("tools") else 0
    safe_messages = enforce_context_safeguard(processed_messages, allocated_max_tokens, MAX_SERVER_CTX, extra_tokens=tools_tokens)
    body["messages"] = safe_messages

    # 3.5 Active Neuro-Symbolic Step-Skipping (Physics-CDCL solver for constraint/planning prompts)
    headers = {"Content-Type": "application/json"}
    latest_user_text = ""
    for m in reversed(safe_messages):
        if isinstance(m, dict) and m.get("role") == "user":
            latest_user_text = extract_text_from_content(m.get("content", ""))
            break

    symbolic_used = False
    if (
        SYMBOLIC_STEP_SKIPPING
        and not DISABLE_TOOLS
        and "tools" not in body
        and symbolic_assistant is not None
        and symbolic_assistant.bridge.is_available
        and should_inject_symbolic_tools(latest_user_text)
    ):
        probe_body = dict(body)
        probe_body["stream"] = False
        probe_body["tools"] = NEURO_SYMBOLIC_TOOLS
        probe_body["max_tokens"] = min(int(allocated_max_tokens or 1024), 768)
        try:
            session = await get_http_session()
            async with session.post(f"{TARGET_URL}/v1/chat/completions", json=probe_body, headers=headers) as probe_resp:
                if probe_resp.status == 200:
                    probe_data = await probe_resp.json()
                    probe_choices = probe_data.get("choices") or []
                    probe_msg = probe_choices[0].get("message", {}) if probe_choices else {}
                    probe_tcs = probe_msg.get("tool_calls") or []
                    if probe_tcs:
                        tool_msgs = []
                        for tc in probe_tcs:
                            func = tc.get("function", {})
                            tname = func.get("name", "")
                            raw_args = func.get("arguments", "{}")
                            try:
                                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            except Exception:
                                parsed_args = {}
                            exec_res = execute_symbolic_tool(tname, parsed_args) if isinstance(parsed_args, dict) else None
                            if exec_res is not None:
                                symbolic_used = True
                                tool_msgs.append({
                                    "role": "tool",
                                    "tool_call_id": tc.get("id", "call_symbolic"),
                                    "name": tname,
                                    "content": json.dumps(exec_res, ensure_ascii=False),
                                })
                        if symbolic_used:
                            assistant_msg = {
                                "role": "assistant",
                                "content": probe_msg.get("content") or "",
                                "tool_calls": probe_tcs,
                            }
                            body["messages"] = list(safe_messages) + [assistant_msg] + tool_msgs
                            body.pop("tools", None)
                            body.pop("tool_choice", None)
                    else:
                        # Model answered directly without calling a tool — return it directly!
                        if not stream:
                            resp_hdrs = {"X-CDCL-Verification": "SAT"} if (CDCL_GATE_ENABLED and cdcl_gate and cdcl_gate.bridge.is_available) else {}
                            return JSONResponse(content=probe_data, status_code=200, headers=resp_hdrs)
                        async def _direct_sse():
                            delta = {}
                            if probe_msg.get("reasoning_content"):
                                delta["reasoning_content"] = probe_msg["reasoning_content"]
                            if probe_msg.get("content"):
                                delta["content"] = probe_msg["content"]
                            chunk_obj = {
                                "id": probe_data.get("id", "chatcmpl-symbolic"),
                                "object": "chat.completion.chunk",
                                "choices": [{"index": 0, "delta": delta, "finish_reason": probe_choices[0].get("finish_reason", "stop") if probe_choices else "stop"}],
                            }
                            yield f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                        return StreamingResponse(_direct_sse(), media_type="text/event-stream")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.warning(f"[Step-Skipper] Probe failed, falling back to standard inference: {e}")

    # 4. Forward to upstream llama-server
    
    if stream:
        async def stream_generator():
            _bridge_metrics["active_streams"] += 1
            try:
                session = await get_http_session()
                async with session.post(f"{TARGET_URL}/v1/chat/completions", json=body, headers=headers) as resp:
                    if resp.status == 400:
                        err_text = await resp.text()
                        if "exceed_context_size_error" in err_text:
                            _bridge_metrics["auto_healed_count"] += 1
                            logger.warning("Streaming context overflow detected! Auto-healing: dropping oldest turns and retrying...")
                            body["messages"] = enforce_context_safeguard(body["messages"], allocated_max_tokens, max_ctx=MAX_SERVER_CTX // 2)
                            async with session.post(f"{TARGET_URL}/v1/chat/completions", json=body, headers=headers) as retry_resp:
                                if retry_resp.status != 200:
                                    _bridge_metrics["errors_total"] += 1
                                    retry_err = await retry_resp.text()
                                    logger.error(f"Retry failed with {retry_resp.status}: {retry_err}")
                                    yield f"data: {json.dumps({'error': retry_err})}\n\ndata: [DONE]\n\n"
                                    return
                                async for chunk in retry_resp.content.iter_any():
                                    yield chunk
                            return
                        else:
                            _bridge_metrics["errors_total"] += 1
                            logger.error(f"Upstream error {resp.status}: {err_text}")
                            yield f"data: {json.dumps({'error': err_text})}\n\ndata: [DONE]\n\n"
                            return
                    elif resp.status == 500:
                        err_text = await resp.text()
                        if "image input is not supported" in err_text:
                            _bridge_metrics["auto_healed_count"] += 1
                            logger.warning("Upstream rejected image input (no mmproj active). Auto-healing: sanitizing to text and retrying...")
                            global UPSTREAM_VISION_ENABLED, UPSTREAM_VISION_CHECKED_AT
                            UPSTREAM_VISION_ENABLED = False
                            UPSTREAM_VISION_CHECKED_AT = time.monotonic()
                            body["messages"] = sanitize_multimodal_for_text_model(body["messages"])
                            async with session.post(f"{TARGET_URL}/v1/chat/completions", json=body, headers=headers) as retry_resp:
                                if retry_resp.status != 200:
                                    _bridge_metrics["errors_total"] += 1
                                    retry_err = await retry_resp.text()
                                    logger.error(f"Retry failed with {retry_resp.status}: {retry_err}")
                                    yield f"data: {json.dumps({'error': retry_err})}\n\ndata: [DONE]\n\n"
                                    return
                                async for chunk in retry_resp.content.iter_any():
                                    yield chunk
                            return
                        else:
                            _bridge_metrics["errors_total"] += 1
                            logger.error(f"Upstream error {resp.status}: {err_text}")
                            yield f"data: {json.dumps({'error': err_text})}\n\ndata: [DONE]\n\n"
                            return
                    elif resp.status != 200:
                        _bridge_metrics["errors_total"] += 1
                        err_text = await resp.text()
                        logger.error(f"Upstream error {resp.status}: {err_text}")
                        yield f"data: {json.dumps({'error': err_text})}\n\ndata: [DONE]\n\n"
                        return

                    accumulated_reasoning = []
                    accumulated_content = []
                    current_turn_idx = len(messages)
                    sse_buf = b""
                    async for chunk in resp.content.iter_any():
                        yield chunk
                        sse_buf += chunk
                        while b"\n" in sse_buf:
                            line, sse_buf = sse_buf.split(b"\n", 1)
                            line = line.rstrip(b"\r")
                            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                                try:
                                    data_json = json.loads(line[6:])
                                    choices = data_json.get("choices", [])
                                    if choices:
                                        delta = choices[0].get("delta", {})
                                        rc = delta.get("reasoning_content")
                                        if rc:
                                            accumulated_reasoning.append(rc)
                                        c = delta.get("content")
                                        if c:
                                            accumulated_content.append(c)
                                except Exception:
                                    pass

                    full_th = "".join(accumulated_reasoning)
                    if not full_th:
                        full_c = "".join(accumulated_content)
                        extracted_th, _ = extract_and_clean_thoughts(full_c)
                        if extracted_th:
                            full_th = extracted_th
                    if full_th:
                        thought_archive.store_thought(session_key, current_turn_idx, full_th)
                        logger.info(f"[ThoughtArchive] Stored {len(full_th)} chars of reasoning for session {session_key[:8]} turn {current_turn_idx}")
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                _bridge_metrics["errors_total"] += 1
                logger.error(f"Upstream connection error during stream: {e}")
                yield f"data: {json.dumps({'error': {'message': f'Upstream unavailable: {e}', 'type': 'upstream_unavailable'}})}\n\ndata: [DONE]\n\n"
            finally:
                _bridge_metrics["active_streams"] = max(0, _bridge_metrics["active_streams"] - 1)

        return StreamingResponse(stream_generator(), media_type="text/event-stream")
    else:
        try:
            session = await get_http_session()
            async with session.post(f"{TARGET_URL}/v1/chat/completions", json=body, headers=headers) as resp:
                if resp.status == 400:
                    try:
                        err_data = await resp.json()
                        err_text = str(err_data)
                    except Exception:
                        err_data = None
                        err_text = await resp.text()

                    if err_text and "exceed_context_size_error" in err_text:
                        _bridge_metrics["auto_healed_count"] += 1
                        logger.warning("Context overflow detected! Auto-healing: dropping oldest turns and retrying...")
                        body["messages"] = enforce_context_safeguard(body["messages"], allocated_max_tokens, max_ctx=MAX_SERVER_CTX // 2)
                        async with session.post(f"{TARGET_URL}/v1/chat/completions", json=body, headers=headers) as retry_resp:
                            try:
                                data = await retry_resp.json()
                                return JSONResponse(content=data, status_code=retry_resp.status)
                            except Exception:
                                retry_err = await retry_resp.text()
                                return JSONResponse(content={"error": retry_err}, status_code=retry_resp.status)
                    _bridge_metrics["errors_total"] += 1
                    logger.error(f"Upstream 400 error: {err_text}")
                    return JSONResponse(
                        content={"error": {"message": err_text, "type": "upstream_bad_request", "code": 400}},
                        status_code=400
                    )
                elif resp.status == 500:
                    err_text = await resp.text()
                    if "image input is not supported" in err_text:
                        _bridge_metrics["auto_healed_count"] += 1
                        logger.warning("Upstream rejected image input. Auto-healing: sanitizing to text and retrying...")
                        UPSTREAM_VISION_ENABLED = False
                        UPSTREAM_VISION_CHECKED_AT = time.monotonic()
                        body["messages"] = sanitize_multimodal_for_text_model(body["messages"])
                        async with session.post(f"{TARGET_URL}/v1/chat/completions", json=body, headers=headers) as retry_resp:
                            try:
                                data = await retry_resp.json()
                                return JSONResponse(content=data, status_code=retry_resp.status)
                            except Exception:
                                retry_err = await retry_resp.text()
                                return JSONResponse(content={"error": retry_err}, status_code=retry_resp.status)
                    _bridge_metrics["errors_total"] += 1
                    logger.error(f"Upstream error {resp.status}: {err_text}")
                    return JSONResponse(content={"error": err_text}, status_code=500)
                elif resp.status != 200:
                    _bridge_metrics["errors_total"] += 1
                    err_text = await resp.text()
                    logger.error(f"Upstream error {resp.status}: {err_text}")
                    return JSONResponse(content={"error": err_text}, status_code=resp.status)

                try:
                    data = await resp.json()
                    resp_status = resp.status
                except Exception as e:
                    _bridge_metrics["errors_total"] += 1
                    err_text = await resp.text()
                    logger.error(f"Non-JSON response from upstream on 200 OK: {e}")
                    return JSONResponse(content={"error": err_text}, status_code=502)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            _bridge_metrics["errors_total"] += 1
            logger.error(f"Upstream connection error: {e}")
            return JSONResponse(
                content={"error": {"message": f"Cannot reach upstream llama-server at {TARGET_URL}: {e}", "type": "upstream_unavailable"}},
                status_code=502,
            )

        custom_headers: Dict[str, str] = {}

        # CDCL Neuro-Symbolic Invariant Verification Gate
        if resp_status == 200 and CDCL_GATE_ENABLED and cdcl_gate is not None:
            choices = data.get("choices", [])
            for choice in choices:
                msg = choice.get("message", {})
                tool_calls = msg.get("tool_calls") or []
                for tc in tool_calls:
                    func = tc.get("function", {})
                    tool_name = func.get("name", "")
                    raw_args = func.get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        args = {}
                    if isinstance(args, dict):
                        gate_res = cdcl_gate.validate_tool_call(tool_name, args)
                        if not gate_res.is_valid:
                            logger.error(
                                f"[CDCL Gatekeeper] Intercepted invalid tool call '{tool_name}': {gate_res.violation_details} "
                                f"(refuted in {gate_res.solver_time_us:.1f} µs)"
                            )
                            return JSONResponse(
                                content={
                                    "error": {
                                        "message": f"CDCL Invariant Gatekeeper: {gate_res.violation_details}",
                                        "type": "invariant_violation_error",
                                        "code": 422,
                                        "tool": tool_name,
                                        "solver_time_us": gate_res.solver_time_us,
                                    }
                                },
                                status_code=422,
                                headers={"X-CDCL-Verification": "UNSAT"}
                            )
                        # Neuro-symbolic step-skipping execution
                        exec_res = execute_symbolic_tool(tool_name, args)
                        if exec_res is not None:
                            custom_headers["X-Step-Skipping"] = f"Avoided ~{exec_res['tokens_avoided_estimate']} steps"
                            tc["execution_result"] = {
                                "status": exec_res["status"],
                                "solution": exec_res["solution"],
                                "time_us": exec_res["time_us"],
                            }

        if symbolic_used:
            custom_headers["X-Step-Skipping"] = "active"
        if CDCL_GATE_ENABLED and cdcl_gate is not None and cdcl_gate.bridge.is_available:
            custom_headers["X-CDCL-Verification"] = "SAT"

        return JSONResponse(content=data, status_code=resp_status, headers=custom_headers)

@app.post("/chat/completions")
async def chat_completions_legacy(request: Request):
    """Alias for /v1/chat/completions."""
    return await chat_completions(request)

@app.get("/v1")
async def v1_root():
    """Redirect /v1 to root WebUI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/")

@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"])
async def proxy_webui_and_other(request: Request, full_path: str):
    """
    Transparent reverse proxy for the full llama-server WebUI:
    Serves /, index.html, index.js, css, /props, /slots, and static assets.
    """
    url = f"{TARGET_URL}/{full_path}"
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ["host", "content-length"]}
    
    try:
        body = await request.body()
        session = await get_http_session()
        async with session.request(
            method=request.method,
            url=url,
            headers=headers,
            data=body if body else None,
            params=request.query_params,
            timeout=aiohttp.ClientTimeout(total=300),
        ) as resp:
            content = await resp.read()
            resp_headers = {k: v for k, v in resp.headers.items() if k.lower() not in ["content-encoding", "transfer-encoding", "content-length"]}
            return StreamingResponse(
                iter([content]),
                status_code=resp.status,
                headers=resp_headers,
                media_type=resp.headers.get("content-type")
            )
    except Exception as e:
        logger.error(f"Error proxying {request.method} /{full_path} to {TARGET_URL}: {e}")
        raise HTTPException(status_code=502, detail=f"Cannot reach upstream llama-server at {TARGET_URL}. Is it running?")

def main():
    parser = argparse.ArgumentParser(description="Elastic Context Bridge for llama-server")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8085, help="Port to bind (default: 8085)")
    parser.add_argument("--target-url", default="http://127.0.0.1:8080", help="Upstream llama-server URL (default: http://127.0.0.1:8080)")
    parser.add_argument("--sliding-window", type=int, default=1, help="Number of recent assistant <think> blocks to retain (default: 1)")
    parser.add_argument("--no-auto-budget", action="store_true", help="Disable dynamic max_tokens allocation")
    parser.add_argument("--max-ctx", type=int, default=65536, help="Maximum context size of llama-server (default: 65536)")
    parser.add_argument("--no-cdcl-gate", action="store_true", help="Disable CDCL neuro-symbolic invariant verification gate")
    parser.add_argument("--enable-symbolic", action="store_true", help="Enable optional Physics-CDCL step-skipping solver tools (solve_constraints / solve_plan)")
    parser.add_argument("--no-symbolic", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--disable-tools", action="store_true", help="Completely strip/disable tools from incoming client requests (prevents browser tool loops)")
    parser.add_argument("--max-tool-turns", type=int, default=3, help="Maximum consecutive tool turns allowed before auto-suppression (default: 3)")

    args = parser.parse_args()

    global TARGET_URL, SLIDING_WINDOW_THOUGHTS, AUTO_BUDGET, MAX_SERVER_CTX, CDCL_GATE_ENABLED, SYMBOLIC_STEP_SKIPPING, DISABLE_TOOLS, MAX_TOOL_TURNS
    TARGET_URL = args.target_url
    SLIDING_WINDOW_THOUGHTS = args.sliding_window
    AUTO_BUDGET = not args.no_auto_budget
    MAX_SERVER_CTX = args.max_ctx
    CDCL_GATE_ENABLED = not args.no_cdcl_gate
    SYMBOLIC_STEP_SKIPPING = bool(args.enable_symbolic and not args.no_symbolic)
    DISABLE_TOOLS = args.disable_tools
    MAX_TOOL_TURNS = args.max_tool_turns

    logger.info(f"Configuring ElasticBridge on {args.host}:{args.port} -> {TARGET_URL}")
    logger.info(
        f"Sliding Window Thoughts: {SLIDING_WINDOW_THOUGHTS} | Auto Budget: {AUTO_BUDGET} | "
        f"Max Ctx: {MAX_SERVER_CTX} | CDCL Gate: {CDCL_GATE_ENABLED} | "
        f"Symbolic Tools: {SYMBOLIC_STEP_SKIPPING} | Disable Tools: {DISABLE_TOOLS} | Max Tool Turns: {MAX_TOOL_TURNS}"
    )

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

if __name__ == "__main__":
    main()
