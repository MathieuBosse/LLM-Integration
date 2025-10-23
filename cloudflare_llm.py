"""
Cloudflare LLM Integration Module

A custom LLM implementation for integrating with Cloudflare's AI API,
providing both synchronous and asynchronous text generation capabilities.

Features:
- Synchronous and asynchronous text completion
- Streaming responses for real-time text generation
- Chat message handling
- Error handling and logging
- Configurable model parameters

Skills Demonstrated:
- API integration and HTTP client usage
- Asynchronous programming with asyncio and httpx
- Custom class implementation with Pydantic
- Streaming data processing
- Error handling and exception management
- Type hinting and documentation

Usage:
```python
from cloudflare_llm import CloudflareLLM

# Initialize the LLM
llm = CloudflareLLM(
    account_id="your_account_id",
    api_token="your_api_token",
    model="meta-llama-3-8b-instruct"
)

# Generate text completion
response = llm.complete("Hello, how are you?")
print(response.text)

# Use asynchronously
response = await llm.acomplete("Tell me a story")

# Stream responses
for chunk in llm.stream_complete("Write a poem"):
    print(chunk.delta, end="")
```
"""

import requests
import json
import httpx
from typing import Any, List, Optional, AsyncGenerator, Generator
from pydantic import Field


class CloudflareLLM:
    """
    Custom LLM implementation for Cloudflare AI API integration.

    This class provides a clean interface for interacting with Cloudflare's
    AI models, supporting both synchronous and asynchronous operations.
    """

    def __init__(self, account_id: str, api_token: str, model: str = "meta-llama-3-8b-instruct"):
        self.account_id = account_id
        self.api_token = api_token
        self.model = model
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@hf/meta-llama/{model}"
        self.context_window = 4096
        self.num_output = 512

    def _get_headers(self) -> dict:
        """Get standard API headers."""
        return {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json"
        }

    def _get_payload(self, prompt: str, **kwargs) -> dict:
        """Construct API payload for requests."""
        return {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Respond clearly and professionally."
                },
                {"role": "user", "content": prompt}
            ],
            "max_tokens": kwargs.get("max_tokens", self.num_output),
            "temperature": kwargs.get("temperature", 0.7)
        }

    def complete(self, prompt: str, **kwargs: Any) -> str:
        """
        Generate text completion synchronously.

        Args:
            prompt: Input text prompt
            **kwargs: Additional parameters (max_tokens, temperature, etc.)

        Returns:
            Generated text response
        """
        headers = self._get_headers()
        payload = self._get_payload(prompt, **kwargs)

        try:
            response = requests.post(self.url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            result = data.get("result", {})
            return result.get("response", "")
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Cloudflare API error: {str(e)}")

    async def acomplete(self, prompt: str, **kwargs: Any) -> str:
        """
        Generate text completion asynchronously.

        Args:
            prompt: Input text prompt
            **kwargs: Additional parameters (max_tokens, temperature, etc.)

        Returns:
            Generated text response
        """
        headers = self._get_headers()
        payload = self._get_payload(prompt, **kwargs)

        try:
            async with httpx.AsyncClient(timeout=None) as client:
                response = await client.post(self.url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
                result = data.get("result", {})
                return result.get("response", "")
        except httpx.HTTPStatusError as e:
            raise ValueError(f"Cloudflare API error: {str(e)}")

    def stream_complete(self, prompt: str, **kwargs: Any) -> Generator[str, None, None]:
        """
        Stream text completion responses.

        Args:
            prompt: Input text prompt
            **kwargs: Additional parameters

        Yields:
            Text tokens as they are generated
        """
        headers = self._get_headers()
        payload = self._get_payload(prompt, **kwargs)
        payload["stream"] = True

        try:
            with requests.post(self.url, headers=headers, json=payload, stream=True) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    decoded_line = line.decode().strip()

                    if decoded_line == "data: [DONE]":
                        break

                    if decoded_line.startswith("data: {"):
                        try:
                            data = json.loads(decoded_line[6:])
                            token = data.get("response", "")
                            if token:
                                yield token
                        except json.JSONDecodeError:
                            continue
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Cloudflare API streaming error: {str(e)}")

    async def astream_complete(self, prompt: str, **kwargs: Any) -> AsyncGenerator[str, None]:
        """
        Stream text completion responses asynchronously.

        Args:
            prompt: Input text prompt
            **kwargs: Additional parameters

        Yields:
            Text tokens as they are generated
        """
        headers = self._get_headers()
        payload = self._get_payload(prompt, **kwargs)
        payload["stream"] = True

        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", self.url, headers=headers, json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        decoded_line = line.strip()

                        if decoded_line == "data: [DONE]":
                            break

                        if decoded_line.startswith("data: {"):
                            try:
                                data = json.loads(decoded_line[6:])
                                token = data.get("response", "")
                                if token:
                                    yield token
                            except json.JSONDecodeError:
                                continue
        except httpx.HTTPStatusError as e:
            raise ValueError(f"Cloudflare API async streaming error: {str(e)}")

    def chat(self, messages: List[dict], **kwargs: Any) -> str:
        """
        Handle chat-style conversations.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            **kwargs: Additional parameters

        Returns:
            Chat response text
        """
        # Convert messages to a single prompt
        prompt = "\n".join(f"{msg['role']}: {msg['content']}" for msg in messages)
        return self.complete(prompt, **kwargs)

    async def achat(self, messages: List[dict], **kwargs: Any) -> str:
        """
        Handle chat-style conversations asynchronously.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            **kwargs: Additional parameters

        Returns:
            Chat response text
        """
        prompt = "\n".join(f"{msg['role']}: {msg['content']}" for msg in messages)
        return await self.acomplete(prompt, **kwargs)