# Cloudflare LLM Integration

A custom Python implementation for integrating with Cloudflare's AI API, providing both synchronous and asynchronous text generation capabilities with streaming support.

## Features

- Synchronous and asynchronous text completion
- Real-time streaming responses
- Chat message handling
- Comprehensive error handling
- Configurable model parameters
- Clean, extensible API design

## Skills Demonstrated

- API integration and HTTP client management
- Asynchronous programming with asyncio and httpx
- Custom class design and implementation
- Streaming data processing and parsing
- Error handling and exception management
- Type hinting and professional documentation
- JSON data handling and parsing

## Usage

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
print(response)

# Use asynchronously
response = await llm.acomplete("Tell me a story")

# Stream responses for real-time output
for token in llm.stream_complete("Write a poem"):
    print(token, end="", flush=True)
```

## Dependencies

```
requests>=2.25.0
httpx>=0.20.0
```

## Installation

```bash
pip install requests httpx
```

## API Reference

### CloudflareLLM(account_id, api_token, model)
Initialize the LLM with Cloudflare credentials and model selection.

### complete(prompt, **kwargs) -> str
Generate text completion synchronously.

### acomplete(prompt, **kwargs) -> str
Generate text completion asynchronously.

### stream_complete(prompt, **kwargs) -> Generator[str]
Stream text completion responses in real-time.

### astream_complete(prompt, **kwargs) -> AsyncGenerator[str]
Stream text completion responses asynchronously.

### chat(messages, **kwargs) -> str
Handle chat-style conversations.

### achat(messages, **kwargs) -> str
Handle chat-style conversations asynchronously.

## Configuration

- **account_id**: Your Cloudflare account ID
- **api_token**: Cloudflare API token with AI permissions
- **model**: AI model name (default: "meta-llama-3-8b-instruct")
- **max_tokens**: Maximum output tokens (default: 512)
- **temperature**: Response creativity (default: 0.7)