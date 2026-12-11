"""Official Groq API client wrapper with streaming and safe error handling."""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from config import is_api_key_configured, load_env_config


DEFAULT_REQUEST_TIMEOUT = 30.0


class GroqClientError(RuntimeError):
    """Sanitized, user-friendly error raised when a Groq API call fails."""


class GroqChatClient:
    """Wrapper around the official Groq Python SDK for chat completions."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        client: Optional[Groq] = None,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self.timeout = timeout
        if client is not None:
            self._client = client
            return

        resolved_key = api_key if api_key is not None else load_env_config().api_key
        if not is_api_key_configured(resolved_key):
            raise GroqClientError(
                "GROQ_API_KEY is missing or still set to a placeholder value. "
                "Add your Groq API key to the .env file and restart or retry."
            )

        self._client = Groq(api_key=resolved_key, timeout=self.timeout)

    def stream_chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> Iterator[str]:
        """Stream assistant response text chunks from Groq chat completions."""
        try:
            stream = self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
        except AuthenticationError as exc:
            raise GroqClientError(
                "Authentication failed with Groq API. Please verify your GROQ_API_KEY in .env."
            ) from exc
        except RateLimitError as exc:
            raise GroqClientError(
                "Groq API rate limit reached. Please wait a moment and try again."
            ) from exc
        except APITimeoutError as exc:
            raise GroqClientError(
                "Groq API request timed out. Please check your connection and try again."
            ) from exc
        except APIConnectionError as exc:
            raise GroqClientError(
                "Unable to connect to Groq API. Please check your internet connection."
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", "unknown")
            raise GroqClientError(
                f"Groq API returned an error (HTTP {status_code}). "
                "Please verify the selected model and request parameters."
            ) from exc
        except Exception as exc:
            raise GroqClientError(
                "An unexpected error occurred while communicating with Groq API."
            ) from exc

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Generate a complete non-streaming assistant response."""
        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
            )
            if not response.choices:
                return ""
            return response.choices[0].message.content or ""
        except AuthenticationError as exc:
            raise GroqClientError(
                "Authentication failed with Groq API. Please verify your GROQ_API_KEY in .env."
            ) from exc
        except RateLimitError as exc:
            raise GroqClientError(
                "Groq API rate limit reached. Please wait a moment and try again."
            ) from exc
        except APITimeoutError as exc:
            raise GroqClientError(
                "Groq API request timed out. Please check your connection and try again."
            ) from exc
        except APIConnectionError as exc:
            raise GroqClientError(
                "Unable to connect to Groq API. Please check your internet connection."
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", "unknown")
            raise GroqClientError(
                f"Groq API returned an error (HTTP {status_code}). "
                "Please verify the selected model and request parameters."
            ) from exc
        except Exception as exc:
            raise GroqClientError(
                "An unexpected error occurred while communicating with Groq API."
            ) from exc
