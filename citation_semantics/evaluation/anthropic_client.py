"""
Anthropic API Client

Client for Claude models via Anthropic API with batch processing support.
"""

import time
from typing import Optional, Dict, Any, List
from loguru import logger


class AnthropicClient:
    """Client for Anthropic Claude API with batch processing."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ):
        """
        Initialize Anthropic client.

        Args:
            api_key: Anthropic API key
            model: Model name (default: claude-sonnet-4-20250514)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
        """
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        self._client = None
        self._initialize_client()

        logger.info(f"Anthropic client initialized with model: {model}")

    def _initialize_client(self) -> None:
        """Initialize Anthropic API client."""
        try:
            from anthropic import Anthropic

            # Initialize with only the API key (no proxies or other params)
            self._client = Anthropic(
                api_key=self.api_key,
                # Don't pass any other parameters that might not be supported
            )
            logger.debug("Anthropic API client initialized successfully")
        except ImportError:
            logger.error("anthropic package not installed. Run: pip install anthropic")
            raise
        except TypeError as e:
            logger.error(f"Failed to initialize Anthropic client: {e}")
            logger.error(
                "This might be due to an incompatible anthropic package version."
            )
            logger.error("Try: pip install --upgrade anthropic")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Anthropic client: {e}")
            raise

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: User prompt
            system_prompt: System prompt
            max_tokens: Override max tokens
            temperature: Override temperature

        Returns:
            Generated text
        """
        if not self._client:
            raise RuntimeError("Anthropic client not initialized")

        response = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens or self.max_tokens,
            temperature=temperature or self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.content[0].text

    def generate_structured(
        self, prompt: str, schema: Dict[str, Any], system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate structured output matching a schema.

        Args:
            prompt: User prompt
            schema: Expected output schema
            system_prompt: System prompt

        Returns:
            Structured output dictionary
        """
        # Placeholder implementation
        logger.debug("Generating structured response")
        return {}

    def submit_batch(self, requests: List[Dict[str, Any]]) -> str:
        """
        Submit batch requests to Anthropic API.

        Args:
            requests: List of batch request dictionaries with format:
                {
                    "custom_id": "unique_id",
                    "params": {
                        "model": "claude-sonnet-4-20250514",
                        "max_tokens": 1024,
                        "messages": [{"role": "user", "content": "..."}]
                    }
                }

        Returns:
            Batch ID for tracking
        """
        if not self._client:
            raise RuntimeError("Anthropic client not initialized")

        logger.info(f"Submitting batch with {len(requests)} requests...")

        batch = self._client.messages.batches.create(requests=requests)

        logger.info(f"Batch submitted successfully. Batch ID: {batch.id}")
        logger.info(f"Status: {batch.processing_status}")

        return batch.id

    def get_batch_status(self, batch_id: str) -> Dict[str, Any]:
        """
        Get status of a batch.

        Args:
            batch_id: Batch ID to check

        Returns:
            Dictionary with batch status information
        """
        if not self._client:
            raise RuntimeError("Anthropic client not initialized")

        batch = self._client.messages.batches.retrieve(batch_id)

        return {
            "id": batch.id,
            "status": batch.processing_status,
            "request_counts": {
                "processing": batch.request_counts.processing,
                "succeeded": batch.request_counts.succeeded,
                "errored": batch.request_counts.errored,
                "canceled": batch.request_counts.canceled,
                "expired": batch.request_counts.expired,
            },
            "created_at": batch.created_at,
            "expires_at": batch.expires_at,
        }

    def wait_for_batch(self, batch_id: str, check_interval: int = 60) -> Dict[str, Any]:
        """
        Wait for batch to complete by polling status.

        Args:
            batch_id: Batch ID to monitor
            check_interval: Seconds between status checks (default: 60)

        Returns:
            Final batch status dictionary
        """
        if not self._client:
            raise RuntimeError("Anthropic client not initialized")

        logger.info(f"Waiting for batch {batch_id} to complete...")

        while True:
            status = self.get_batch_status(batch_id)

            logger.info(f"Batch status: {status['status']}")
            logger.info(
                f"  Requests: {status['request_counts']['processing']} processing, "
                f"{status['request_counts']['succeeded']} succeeded, "
                f"{status['request_counts']['errored']} errored"
            )

            if status["status"] == "ended":
                logger.info("✓ Batch processing complete!")
                return status
            elif status["status"] in ["failed", "canceled", "expired"]:
                logger.error(f"✗ Batch processing {status['status']}")
                return status

            time.sleep(check_interval)

    def retrieve_batch_results(self, batch_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve results from a completed batch.

        Args:
            batch_id: Batch ID to retrieve results from

        Returns:
            List of result dictionaries
        """
        if not self._client:
            raise RuntimeError("Anthropic client not initialized")

        logger.info(f"Retrieving results for batch {batch_id}...")

        results_response = self._client.messages.batches.results(batch_id)

        results = []
        for result in results_response:
            results.append(result.model_dump())

        logger.info(f"Retrieved {len(results)} results")

        return results
