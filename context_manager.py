"""Context-window management, token estimation, and automatic turn trimming."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from config import (
    DEFAULT_MAX_RESPONSE_TOKENS,
    DEFAULT_MODEL_ID,
    DEFAULT_SAFETY_MARGIN,
    get_model_context_limit,
)

try:
    import tiktoken
except ImportError:  # pragma: no cover - fallback when tiktoken is unavailable
    tiktoken = None  # type: ignore[assignment]


MESSAGE_OVERHEAD_TOKENS = 4
REPLY_PRIMING_TOKENS = 2
HIGH_USAGE_WARNING_RATIO = 0.80


class ContextBudgetError(ValueError):
    """Raised when the configured context budget cannot accommodate even the system prompt."""


class TokenEstimator:
    """Estimates token counts using tiktoken with a safe character-based fallback."""

    def __init__(self, encoding_name: str = "cl100k_base", force_fallback: bool = False) -> None:
        self._encoding = None
        self.using_tiktoken = False

        if not force_fallback and tiktoken is not None:
            try:
                self._encoding = tiktoken.get_encoding(encoding_name)
                self.using_tiktoken = True
            except Exception:
                # Offline or missing BPE cache: fall back to heuristic estimator.
                self._encoding = None
                self.using_tiktoken = False

    @property
    def method_label(self) -> str:
        """Human-readable label emphasizing that counts are estimates."""
        if self.using_tiktoken:
            return "tiktoken cl100k_base (estimated)"
        return "character heuristic (estimated)"

    def count_text_tokens(self, text: str) -> int:
        """Estimate token count for a plain text string."""
        if not text:
            return 0
        if self._encoding is not None:
            try:
                return len(self._encoding.encode(text))
            except Exception:
                pass
        return max(1, math.ceil(len(text) / 4))

    def count_message_tokens(self, message: Dict[str, str]) -> int:
        """Estimate token count for a single chat message including role/framing overhead."""
        role = message.get("role", "")
        content = message.get("content", "")
        return MESSAGE_OVERHEAD_TOKENS + self.count_text_tokens(role) + self.count_text_tokens(content)

    def count_messages_tokens(self, messages: Sequence[Dict[str, str]]) -> int:
        """Estimate total tokens for a sequence of chat messages."""
        if not messages:
            return 0
        total = sum(self.count_message_tokens(msg) for msg in messages)
        return total + REPLY_PRIMING_TOKENS


@dataclass(frozen=True)
class ContextBuildResult:
    """Snapshot of the prepared API payload and context-window budget metrics."""

    messages: List[Dict[str, str]]
    model: str
    model_context_limit: int
    reserved_output_tokens: int
    safety_margin: int
    available_input_budget: int
    estimated_input_tokens: int
    remaining_input_budget: int
    retained_history_count: int
    removed_in_last_trim: int
    total_removed_messages: int
    user_message_truncated: bool
    warning: Optional[str]
    estimator_label: str


class ContextManager:
    """Manages chronological conversation history within a strict token budget."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL_ID,
        system_prompt: str = "",
        reserved_output_tokens: int = DEFAULT_MAX_RESPONSE_TOKENS,
        safety_margin: int = DEFAULT_SAFETY_MARGIN,
        context_limit_override: Optional[int] = None,
        estimator: Optional[TokenEstimator] = None,
    ) -> None:
        self.model = model.strip() or DEFAULT_MODEL_ID
        self.system_prompt = system_prompt.strip()
        self.reserved_output_tokens = reserved_output_tokens
        self.safety_margin = safety_margin
        self.context_limit_override = context_limit_override
        self.estimator = estimator or TokenEstimator()

        self._history: List[Dict[str, str]] = []
        self.total_removed_messages: int = 0
        self.last_removed_count: int = 0
        self.last_warning: Optional[str] = None
        self.last_user_truncated: bool = False

    @property
    def model_context_limit(self) -> int:
        """Effective context window limit from model metadata or manual override."""
        return get_model_context_limit(self.model, override=self.context_limit_override)

    @property
    def available_input_budget(self) -> int:
        """Available input budget = Model context limit - Reserved output - Safety margin."""
        return self.model_context_limit - self.reserved_output_tokens - self.safety_margin

    @property
    def history(self) -> List[Dict[str, str]]:
        """Chronological list of retained non-system conversation messages."""
        return [dict(msg) for msg in self._history]

    def update_config(
        self,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        reserved_output_tokens: Optional[int] = None,
        safety_margin: Optional[int] = None,
        context_limit_override: Optional[int] = None,
    ) -> None:
        """Update model or budget configuration dynamically."""
        if model is not None:
            self.model = model.strip() or self.model
        if system_prompt is not None:
            self.system_prompt = system_prompt.strip()
        if reserved_output_tokens is not None:
            self.reserved_output_tokens = reserved_output_tokens
        if safety_margin is not None:
            self.safety_margin = safety_margin
        self.context_limit_override = context_limit_override

    def add_message(self, role: str, content: str) -> None:
        """Append a user or assistant message in chronological order."""
        if role not in ("user", "assistant"):
            raise ValueError(f"Unsupported message role: {role!r}. Expected 'user' or 'assistant'.")
        self._history.append({"role": role, "content": content})

    def clear(self) -> None:
        """Reset conversation history and removal counters."""
        self._history.clear()
        self.total_removed_messages = 0
        self.last_removed_count = 0
        self.last_warning = None
        self.last_user_truncated = False

    def _system_message_list(self) -> List[Dict[str, str]]:
        if self.system_prompt:
            return [{"role": "system", "content": self.system_prompt}]
        return []

    def _validate_budget_for_system(self) -> int:
        budget = self.available_input_budget
        if budget <= 0:
            raise ContextBudgetError(
                f"Available input budget must be positive (got {budget}). "
                "Increase the context window or reduce reserved output tokens / safety margin."
            )
        system_msgs = self._system_message_list()
        if system_msgs:
            sys_tokens = self.estimator.count_messages_tokens(system_msgs)
            if sys_tokens >= budget:
                raise ContextBudgetError(
                    f"System prompt alone (~{sys_tokens} estimated tokens) leaves no room "
                    f"in the available input budget ({budget} tokens)."
                )
        return budget

    @staticmethod
    def _pop_oldest_turn(messages: List[Dict[str, str]]) -> int:
        """Remove the oldest complete conversation turn from the front of messages."""
        if not messages:
            return 0
        if messages[0]["role"] == "user" and len(messages) >= 2 and messages[1]["role"] == "assistant":
            del messages[:2]
            return 2
        del messages[0]
        return 1

    def _truncate_text_to_fit(
        self,
        prefix_messages: List[Dict[str, str]],
        role: str,
        content: str,
        budget: int,
    ) -> str:
        """Binary-search truncate content so prefix_messages + new message <= budget."""
        ellipsis = "... [truncated to fit context budget]"
        candidate = {"role": role, "content": ellipsis}
        if self.estimator.count_messages_tokens(prefix_messages + [candidate]) > budget:
            ellipsis = "..."
            candidate = {"role": role, "content": ellipsis}
            if self.estimator.count_messages_tokens(prefix_messages + [candidate]) > budget:
                ellipsis = ""

        low, high = 0, len(content)
        best = ellipsis
        while low <= high:
            mid = (low + high) // 2
            trial_text = (content[:mid].rstrip() + (" " + ellipsis if ellipsis else "")).strip()
            trial_msgs = prefix_messages + [{"role": role, "content": trial_text}]
            if self.estimator.count_messages_tokens(trial_msgs) <= budget:
                best = trial_text
                low = mid + 1
            else:
                high = mid - 1
        return best

    def prepare_request(self, new_user_message: str, commit: bool = True) -> ContextBuildResult:
        """Build a budget-compliant API payload with the latest user message preserved."""
        budget = self._validate_budget_for_system()
        system_msgs = self._system_message_list()
        working_history = [dict(m) for m in self._history]
        latest_user = {"role": "user", "content": new_user_message}

        removed_now = 0
        truncated = False

        while working_history:
            candidate = system_msgs + working_history + [latest_user]
            if self.estimator.count_messages_tokens(candidate) <= budget:
                break
            removed_now += self._pop_oldest_turn(working_history)

        candidate = system_msgs + working_history + [latest_user]
        if self.estimator.count_messages_tokens(candidate) > budget:
            truncated_content = self._truncate_text_to_fit(
                prefix_messages=system_msgs,
                role="user",
                content=new_user_message,
                budget=budget,
            )
            latest_user = {"role": "user", "content": truncated_content}
            truncated = True
            candidate = system_msgs + [latest_user]

        estimated_tokens = self.estimator.count_messages_tokens(candidate)
        remaining = max(0, budget - estimated_tokens)

        warnings: List[str] = []
        if removed_now > 0:
            warnings.append(
                f"Context limit reached: removed {removed_now} older message(s) "
                "while preserving the system prompt and recent turns."
            )
        if truncated:
            warnings.append(
                "Your latest message exceeded the remaining input budget and was truncated to fit."
            )
        elif budget > 0 and (estimated_tokens / budget) >= HIGH_USAGE_WARNING_RATIO:
            pct = int((estimated_tokens / budget) * 100)
            warnings.append(
                f"Context usage is at ~{pct}% of the available input budget; "
                "older turns may be trimmed soon."
            )

        warning_text = " ".join(warnings) if warnings else None

        if commit:
            working_history.append(latest_user)
            self._history = working_history
            self.total_removed_messages += removed_now
            self.last_removed_count = removed_now
            self.last_warning = warning_text
            self.last_user_truncated = truncated

        retained_count = len(working_history) if commit else len(working_history) + 1
        total_removed = self.total_removed_messages if commit else self.total_removed_messages + removed_now

        return ContextBuildResult(
            messages=candidate,
            model=self.model,
            model_context_limit=self.model_context_limit,
            reserved_output_tokens=self.reserved_output_tokens,
            safety_margin=self.safety_margin,
            available_input_budget=budget,
            estimated_input_tokens=estimated_tokens,
            remaining_input_budget=remaining,
            retained_history_count=retained_count,
            removed_in_last_trim=removed_now,
            total_removed_messages=total_removed,
            user_message_truncated=truncated,
            warning=warning_text,
            estimator_label=self.estimator.method_label,
        )

    def get_metrics(self) -> ContextBuildResult:
        """Return current context-window metrics without mutating conversation history."""
        budget = self.available_input_budget
        system_msgs = self._system_message_list()
        current_messages = system_msgs + [dict(m) for m in self._history]
        estimated_tokens = self.estimator.count_messages_tokens(current_messages)
        remaining = max(0, budget - estimated_tokens)

        warning = self.last_warning
        if warning is None and budget > 0 and (estimated_tokens / budget) >= HIGH_USAGE_WARNING_RATIO:
            pct = int((estimated_tokens / budget) * 100)
            warning = (
                f"Context usage is at ~{pct}% of the available input budget; "
                "older turns may be trimmed soon."
            )

        return ContextBuildResult(
            messages=current_messages,
            model=self.model,
            model_context_limit=self.model_context_limit,
            reserved_output_tokens=self.reserved_output_tokens,
            safety_margin=self.safety_margin,
            available_input_budget=max(0, budget),
            estimated_input_tokens=estimated_tokens,
            remaining_input_budget=remaining,
            retained_history_count=len(self._history),
            removed_in_last_trim=self.last_removed_count,
            total_removed_messages=self.total_removed_messages,
            user_message_truncated=self.last_user_truncated,
            warning=warning,
            estimator_label=self.estimator.method_label,
        )
