"""
OpenAI-compatible LLM client for vLLM inference via Vast.ai.

Supports structured output with automatic prompt building and system/user concatenation
for models like Qwen 3 that don't support system prompts.
"""

import json
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Type

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError
from loguru import logger


@dataclass
class OpenAIConfig:
    """Configuration for OpenAI-compatible LLM inference."""

    model: str = "Qwen/Qwen3-8B"
    temperature: float = 0.1
    max_tokens: int = 1024
    base_url: str = "http://localhost:8000/v1"  # vLLM default
    api_key: str = "EMPTY"  # vLLM doesn't need key, or set for Vast.ai

    # Sampling parameters
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None

    # Performance
    timeout: int = 120
    max_retries: int = 3

    # Advanced options
    use_guided_json: bool = False  # Force valid JSON output (vLLM only)
    enable_thinking: bool = True  # Enable thinking mode for Qwen 3
    extra_body: Optional[Dict[str, Any]] = None


class OpenAIClient:
    """
    OpenAI-compatible LLM client for relationship extraction.

    Features:
    - Automatic prompt building with system/user concatenation
    - Structured output with Pydantic validation
    - Async batch processing for high throughput
    - Built-in retry logic
    """

    def __init__(self, config: Optional[OpenAIConfig] = None):
        """
        Initialize OpenAI-compatible LLM client.

        Args:
            config: OpenAIConfig instance. If None, uses default config.
        """
        self.config = config or OpenAIConfig()
        self._llm: Optional[ChatOpenAI] = None
        self._structured_cache: Dict[str, ChatOpenAI] = {}

    def _get_llm(self) -> ChatOpenAI:
        """Lazily initialized ChatOpenAI client."""
        if self._llm is None:
            kwargs = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "base_url": self.config.base_url,
                "api_key": self.config.api_key,
                "timeout": self.config.timeout,
                "max_retries": self.config.max_retries,
            }

            # Add thinking mode for Qwen 3
            if self.config.enable_thinking:
                kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": True}
                }

            # Optional parameters
            if self.config.top_p is not None:
                kwargs["top_p"] = self.config.top_p
            if self.config.frequency_penalty is not None:
                kwargs["frequency_penalty"] = self.config.frequency_penalty
            if self.config.presence_penalty is not None:
                kwargs["presence_penalty"] = self.config.presence_penalty

            # Extra body for custom parameters
            if self.config.extra_body is not None:
                if "extra_body" in kwargs:
                    kwargs["extra_body"].update(self.config.extra_body)
                else:
                    kwargs["extra_body"] = self.config.extra_body

            self._llm = ChatOpenAI(**kwargs)
        return self._llm

    def _get_structured_llm(self, schema: Type[BaseModel]) -> ChatOpenAI:
        """
        Get LLM with structured output for a given Pydantic schema.

        Args:
            schema: Pydantic model class for structured output

        Returns:
            ChatOpenAI instance configured for structured output
        """
        cache_key = f"{schema.__name__}_guided_{self.config.use_guided_json}"

        if cache_key not in self._structured_cache:
            llm = self._get_llm()

            # Add guided JSON if using vLLM
            if self.config.use_guided_json:
                kwargs = llm._default_params.copy()
                if "model_kwargs" not in kwargs:
                    kwargs["model_kwargs"] = {}
                kwargs["model_kwargs"]["guided_json"] = schema.schema_json()
                llm = ChatOpenAI(**kwargs)

            # Add structured output and retry logic
            self._structured_cache[cache_key] = llm.with_structured_output(
                schema, method="json_mode"
            ).with_retry(
                retry_if_exception_type=(
                    OutputParserException,
                    ValidationError,
                    json.JSONDecodeError,
                ),
                stop_after_attempt=self.config.max_retries,
                wait_exponential_jitter=True,
            )
        return self._structured_cache[cache_key]

    def _build_messages(
        self, system_prompt: str, user_prompt: str
    ) -> List[BaseMessage]:
        """
        Build message list with system/user concatenation.

        Qwen 3 doesn't support system prompts well, so we concatenate them.

        Args:
            system_prompt: System instruction
            user_prompt: User query/input

        Returns:
            List of messages ready for LLM
        """
        # Concatenate system and user prompts for better performance with Qwen 3
        combined_prompt = f"{system_prompt}\n\n{user_prompt}"
        return [HumanMessage(content=combined_prompt)]

    # ========== Core Methods ==========

    async def ainvoke(
        self, system_prompt: str, user_prompt: str, schema: Type[BaseModel]
    ) -> Optional[BaseModel]:
        """
        Async invoke LLM with structured output (single request).

        Args:
            system_prompt: System instruction
            user_prompt: User query/input
            schema: Pydantic schema for structured output

        Returns:
            Validated Pydantic model instance or None on failure
        """
        try:
            messages = self._build_messages(system_prompt, user_prompt)
            llm = self._get_structured_llm(schema)
            result = await llm.ainvoke(messages)
            return result
        except Exception as e:
            logger.error(f"Async invoke failed: {e}")
            return None

    def invoke(
        self, system_prompt: str, user_prompt: str, schema: Type[BaseModel]
    ) -> Optional[BaseModel]:
        """
        Sync invoke LLM with structured output (single request).

        Args:
            system_prompt: System instruction
            user_prompt: User query/input
            schema: Pydantic schema for structured output

        Returns:
            Validated Pydantic model instance or None on failure
        """
        try:
            messages = self._build_messages(system_prompt, user_prompt)
            llm = self._get_structured_llm(schema)
            result = llm.invoke(messages)
            return result
        except Exception as e:
            logger.error(f"Sync invoke failed: {e}")
            return None

    async def abatch(
        self,
        prompts: List[Dict[str, str]],
        schema: Type[BaseModel],
        max_concurrency: int = 16,
    ) -> List[Optional[BaseModel]]:
        """
        Async batch invoke LLM with multiple requests (FASTEST!).

        Args:
            prompts: List of dicts with 'system_prompt' and 'user_prompt' keys
            schema: Pydantic schema for structured output
            max_concurrency: Max concurrent requests (default: 16)

        Returns:
            List of validated Pydantic model instances (None for failures)
        """
        try:
            # Build all messages
            messages_list = [
                self._build_messages(p["system_prompt"], p["user_prompt"])
                for p in prompts
            ]

            # Get structured LLM
            llm = self._get_structured_llm(schema)

            # Batch invoke with concurrency control
            config = {"max_concurrency": max_concurrency}
            results = await llm.abatch(messages_list, config=config)

            return results
        except Exception as e:
            logger.error(f"Async batch failed: {e}")
            return [None] * len(prompts)

    def batch(
        self, prompts: List[Dict[str, str]], schema: Type[BaseModel]
    ) -> List[Optional[BaseModel]]:
        """
        Sync batch invoke LLM with multiple requests.

        Args:
            prompts: List of dicts with 'system_prompt' and 'user_prompt' keys
            schema: Pydantic schema for structured output

        Returns:
            List of validated Pydantic model instances (None for failures)
        """
        try:
            # Build all messages
            messages_list = [
                self._build_messages(p["system_prompt"], p["user_prompt"])
                for p in prompts
            ]

            # Get structured LLM
            llm = self._get_structured_llm(schema)

            # Batch invoke
            results = llm.batch(messages_list)

            return results
        except Exception as e:
            logger.error(f"Sync batch failed: {e}")
            return [None] * len(prompts)
