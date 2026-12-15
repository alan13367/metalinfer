# qwen-mlx

A small, fast inference engine for **Qwen4-35B-A3B** on Apple Silicon, written from scratch in C++ and Metal. It is built to run a coding agent locally, with a context of 262,144 tokens.

- No Python and no dependencies beyond macOS. It reads the MLX-format weights directly but does not use the MLX library.
- OpenAI-compatible server with streaming, tool calls and reasoning, plus a terminal chat.
- Conversations stay cached, so each turn only processes the tokens that are new.
- Speculative decoding with the model's own MTP head.
- The 12.8 GB n-gram table is streamed from SSD and never fully loaded.

It runs this one model: [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp). The kernels are specialised for its shapes and quantisation.

## Requirements

- An Apple Silicon Mac with 36 GB of memory or more. The model takes 22.6 GB, and a full context about 4 GB on top.
- macOS 15 or later, and the Xcode command line tools.
- 33 GB of disk space for the model, preferably on the internal SSD.

Developed and tested only on an M4 Max (32-core GPU, 36 GB) with macOS 27.

## Getting started

```sh
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
    --local-dir ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
make
./qwen-mlx chat
```

If the model is somewhere else, pass `--model DIR` or set `QWEN_MLX_MODEL`. Run `./qwen-mlx` without arguments for all commands and options.

## Using it with a coding agent

```sh
./qwen-mlx serve 8080
```

The API is at `http://localhost:8080/v1`. Any model name and API key are accepted. Tested with opencode, Qwen Code and pi.

**opencode**, in `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "local/qwen",
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qwen-mlx",
      "options": { "baseURL": "http://localhost:8080/v1", "apiKey": "none" },
      "models": {
        "qwen": {
          "name": "Qwen",
          "reasoning": true,
          "tool_call": true,
          "limit": { "context": 262144, "output": 32768 }
        }
      }
    }
  }
}
```

**Qwen Code**:

```sh
OPENAI_BASE_URL=http://localhost:8080/v1 OPENAI_API_KEY=none OPENAI_MODEL=qwen qwen --auth-type openai
```

**pi**, in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "local": {
      "baseUrl": "http://localhost:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "models": [{
        "id": "qwen", "name": "Qwen", "reasoning": true, "input": ["text"],
        "contextWindow": 262144, "maxTokens": 32768,
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
      }]
    }
  }
}
```

### Server notes

- **There is no authentication.** The server only listens on localhost unless you pass `--host`.
- Requests are answered one at a time, in order. Waiting requests get keep-alive messages.
- A cancelled request keeps the part of the prompt it had already processed.
- `reasoning_effort` takes `xhigh`, `high` (default), `low` and `off`. Other common names are mapped to these.
- The model stays in memory for 10 minutes after the last request. After that macOS may reclaim it, and the next request starts more slowly.
- Not supported: images, forced tool choice, JSON schema output, and the Anthropic and OpenAI Responses APIs.

## Performance

Measured on an M4 Max (32-core GPU, 36 GB).

| | |
|---|---|
| Generation, short chats | 104–113 tok/s |
| Generation, 256k tokens of context | 89–101 tok/s |
| Generation without speculative decoding | 83 tok/s |
| Prompt processing, 2k to 7.5k tokens | 890–1,140 tok/s |
| Prompt processing, 255,611 tokens | 870–905 tok/s (just under 5 minutes) |
| Next turn after a 256k-token prompt | first token in 0.35 s |

Prompt processing is slowest for text the Mac has not seen lately, because its n-gram rows then come from the SSD.

## Accuracy

Checked against the MLX implementation at full precision (fp32), on 648 positions over eight prompts of 5 to 30,000 tokens:

| | Same top token | Mean logit difference, range over prompts |
|---|---|---|
| qwen-mlx | 639 / 648 | 0.21–0.33 |
| MLX, bf16 | 627 / 648 | 0.28–0.41 |

The comparison stops at 30,000 tokens. Beyond that, the check was a retrieval test: in a 255,611-token prompt, three facts hidden at 10%, 50% and 95% were all found.

The KV cache is stored in 8 bits, which costs a little accuracy and keeps a full context at about 3.3 GB.

## Development

```sh
make test           # unit tests, no model needed
make model-tests    # tests against the model, see tests/model/README.md
```

[docs/architecture.md](docs/architecture.md) describes the structure of the code and the main design decisions. `./qwen-mlx prof` shows the GPU time per kernel.
