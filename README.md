# MiniCPM5-15B-A2.5B-qnm (`qnm_chat`)

A pure C, CPU-only inference runtime (`qnm_chat` v3.0-qnm) for running **MiniCPM5-15B-A2.5B-qnm** in the standalone `.qnm` (QNM1 v3) format—with zero GPU, CUDA, or external library dependencies.

The model checkpoint is available on Hugging Face:
- **Model Repository**: [https://huggingface.co/WiTi4Bit/MiniCPM5-15B-A2.5B-qnm](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2FWiTi4Bit%2FMiniCPM5-15B-A2.5B-qnm)

## Features

- **Zero-Copy Memory Mapping**: Maps `.qnm` weights directly from disk via `mmap` (Linux) or `CreateFileMapping` / `MapViewOfFile` (Windows) without copying weights into heap RAM.
- **Self-Contained `.qnm` Container**: Embeds `config.json` and the parsed `tokenizer.qnm` (`QKV1`) binary vocabulary inside a single model file.
- **CPU SIMD Acceleration**: Runtime CPUID dispatch for **AVX2 + FMA + F16C** and **SSE2** integer dot-product kernels (`Q4M x Q16` default, optional `Q4M x Q8`, or `FP32` exact mode), with a portable scalar fallback.
- **MiniCPM5-MoE Architecture Support**: Implements `minicpm5_moe` (gated attention, sigmoid + correction-bias MoE routing with shared experts, 2-norm RMSNorm, SiLU MLP, softmax attention, ChatML template, and `<think>` / `</think>` reasoning formatting).
- **Multiple Run Modes**: Interactive CLI chat with persistent KV cache, one-shot prompt execution, and a local **OpenAI-compatible HTTP API server** (`--serve`) with SSE streaming and prefix-cache reuse.

## 1. Download the Model

Download `model.qnm` from Hugging Face ([WiTi4Bit/MiniCPM5-15B-A2.5B-qnm](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2FWiTi4Bit%2FMiniCPM5-15B-A2.5B-qnm)) using one of the methods below.

### Option A: Using Hugging Face CLI

```bash
pip install -U huggingface_hub
hf download WiTi4Bit/MiniCPM5-15B-A2.5B-qnm --local-dir ./MiniCPM5-15B-A2.5B-qnm
```

### Option B: Using Git LFS

```bash
git lfs install
git clone https://huggingface.co/WiTi4Bit/MiniCPM5-15B-A2.5B-qnm
```

### Option C: Direct Download (`curl` / `wget`)

```bash
mkdir -p MiniCPM5-15B-A2.5B-qnm
curl -L -o MiniCPM5-15B-A2.5B-qnm/model.qnm \
  https://huggingface.co/WiTi4Bit/MiniCPM5-15B-A2.5B-qnm/resolve/main/model.qnm
```

## 2. Compilation

The runtime consists of three source files: `qnm_chat.c`, `qnm_runtime.c`, and `qnm_runtime.h`.

### Linux (GCC)

Requires `gcc` (C11) and POSIX threads (`pthread`).

```bash
gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread \
  -o qnm_chat qnm_chat.c qnm_runtime.c -lm
```

> **Note:** `-msse2` is the baseline flag; AVX2, FMA, and F16C kernels in `qnm_runtime.c` are compiled with target attributes and selected automatically at runtime if supported by your CPU.

### Windows (MinGW-w64 / GCC)

Requires MinGW-w64 `gcc`. Link against `-lws2_32` for the built-in `--serve` HTTP API mode.

```bat
gcc -O3 -std=c11 -msse2 -o qnm_chat.exe qnm_chat.c qnm_runtime.c -lm -lws2_32
```

### Optional: Building Shared Libraries

- **Linux (`libqnm.so`)**:
  ```bash
  gcc -O3 -std=c11 -D_GNU_SOURCE -shared -fPIC -msse2 -o libqnm.so qnm_runtime.c -lm
  ```
- **Windows Engine DLL (without `main`, e.g., for WinUI 3 P/Invoke)**:
  ```bat
  gcc -O3 -std=c11 -shared -DQNM_NO_MAIN -msse2 -o qnm_engine.dll qnm_chat.c qnm_runtime.c -lm -lws2_32
  ```

## 3. Usage

You can pass either the path to `model.qnm` directly or the directory containing `model.qnm`.

### Interactive Chat Mode

By default, `qnm_chat` uses an Indonesian system prompt (`"Selalu jawab dan berikan respons dalam Bahasa Indonesia."`). Pass `-s` to set an English or custom system prompt.

**Linux:**
```bash
./qnm_chat ./MiniCPM5-15B-A2.5B-qnm/model.qnm -s "You are a helpful assistant."
```

**Windows:**
```bat
qnm_chat.exe .\MiniCPM5-15B-A2.5B-qnm\model.qnm -s "You are a helpful assistant."
```

### One-Shot Prompt Mode

Use `-p` (or `--prompt`) to answer a single prompt and exit:

```bash
./qnm_chat ./MiniCPM5-15B-A2.5B-qnm -p "Explain Mixture-of-Experts in three sentences." -s "You are a helpful assistant."
```

### Local OpenAI-Compatible API Server (`--serve`)

Start a local HTTP server exposing `/v1/chat/completions`, `/v1/models`, and `/health` (default bind: `127.0.0.1:8080`):

```bash
./qnm_chat ./MiniCPM5-15B-A2.5B-qnm --serve 8080 -s "You are a helpful assistant."
```

Example request using `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniCPM5-15B-A2.5B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7,
    "stream": true
  }'
```

- Supports both streaming (`"stream": true` via SSE) and non-streaming responses (separating `<think>` blocks into `reasoning_content`).
- Automatically reuses the KV-cache prefix across consecutive requests that share the same message history.

## 4. Interactive Chat Commands

While in interactive mode, you can use the following slash commands:

| Command | Description |
| :--- | :--- |
| `/help` | Show available interactive commands |
| `/reset` or `/new` | Clear conversation history and reset KV cache |
| `/system TEXT` | Update the system prompt and reset the conversation |
| `/system` | Remove the system prompt and reset the conversation |
| `/read PATH` | Load a text file (up to 1 MB) as context for your next message |
| `/save PATH` | Save the current session transcript to a file |
| `/temp F` | Set sampling temperature (e.g. `/temp 0.7`, `0` = greedy) |
| `/topk N` | Set top-k value |
| `/topp F` | Set nucleus top-p value (`0.0` to `1.0`) |
| `/penalty F` | Set repetition penalty (`>= 1.0`) |
| `/quit` or `/exit` | Exit `qnm_chat` |

## 5. CLI Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `-p, --prompt TEXT` | *(none)* | Run in one-shot mode and exit after answering |
| `-s, --system TEXT` | Indonesian default | System prompt |
| `-n, --max-new N` | `32000` | Maximum generated tokens (`0` = unlimited up to context) |
| `-t, --temp F` | `0.70` | Sampling temperature (`0` = greedy decoding) |
| `--top-k N` | `0` | Top-k sampling (`0` = effectively unlimited, capped at 4096) |
| `--top-p F` | `0.90` | Nucleus (top-p) sampling threshold |
| `--rep-penalty F` | `1.0` | Repetition penalty (`>= 1.0`) |
| `--rep-window N` | `256` | Token window for repetition penalty |
| `--seed N` | `42` | RNG seed (`0` = random seed) |
| `--ctx N` | `4096` | Context window size (capped by model `max_position_embeddings`) |
| `--threads N` | Auto (up to 8) | Worker threads for matrix-vector operations (max `32`) |
| `--attention MODE` | Auto (`softmax`) | `dr9` or `softmax` (automatically `softmax` for MiniCPM5) |
| `--serve [PORT]` | `8080` | Start local OpenAI-compatible HTTP server |
| `--host HOST` | `127.0.0.1` | Bind address for `--serve` |
| `--port N` | `8080` | Port for `--serve` |
| `--api-model NAME` | Derived from path | Override the model ID returned by `/v1/models` |
| `--stream` | Off | Flush `stdout` after every token |
| `-v, --verbose` | Off | Print detailed model info and generation stats to `stderr` |
| `-h, --help` | — | Display CLI help |

## 6. Environment Variables

| Variable | Values | Description |
| :--- | :--- | :--- |
| `QNM_CHAT_EXACT` | `1` | Force `Q4M x FP32` dot product (highest precision, slower) |
| `QNM_CHAT_ACT` | `q8` | Use `Q8` activation quantization instead of default `Q16` |
| `QNM_CHAT_AFFINITY` | `0` / `1` | Pin worker threads to logical CPUs (enabled by default; `0` disables) |
| `QNM_CHAT_POLL` | `0`..`100` | Spin-wait iterations before thread sleep (`50` default; `0` disables spin) |
| `QNM_CHAT_PRIORITY` | `high` | (Windows) Set process priority to `HIGH_PRIORITY_CLASS` |
| `QNM_CHAT_NO_POPULATE` | `1` | (Linux) Disable `MAP_POPULATE` prefaulting for models larger than RAM |
| `QNM_CHAT_HUGEPAGE` | `1` | Copy mmap into anonymous hugepage-backed memory (requires RAM >= file size) |

## License & Attribution

Developed by **Tim Riset Independent Rekayasa AI Pokdartik** (`witiai@pokdartik.or.id`).  
Copyright © POKDARTIK 2026.

Licensed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license:  
[https://creativecommons.org/licenses/by-nc/4.0/](https://www.google.com/search?q=https%3A%2F%2Fcreativecommons.org%2Flicenses%2Fby-nc%2F4.0%2F)

> **Non-Commercial Use Only:** Selling or using this software for commercial purposes without written permission from the copyright holder is prohibited.
