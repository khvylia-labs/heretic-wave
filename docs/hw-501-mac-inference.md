# HW-501 · Local inference on Apple M1 Pro

Measured on 2026-12-01 using an Apple M1 Pro with 16 GiB unified memory on battery power, macOS 27.0, and Ollama 0.40.19.

## Working profile

- Model `qwen3.5:4b-q4_K_M`, GGUF Q4_K_M, Ollama manifest digest `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
- Ollama's model list reports 3,324,173,934 bytes for the cached artifact. Resident memory estimates are in the table.
- Native Qwen3.5 chat renderer through `/api/chat`. Ollama's template view prints `{{ .Prompt }}`. The server log reported 33/33 layers offloaded to Metal.
- One request at a time, text-only, `think=false`, temperature 0, seed 41, and at most 96 output tokens. Keep the model resident for up to two minutes between requests. Start at `num_ctx=2048` for short tasks and choose 4096 for more context.

## Measurements

Each cell is the median of three runs. Time to first token is elapsed wall time from the local HTTP request to the first nonempty streamed content. Generation speed uses Ollama's output token count and evaluation duration.

| Context | Model state | First content | Ollama load time | Generation | Ollama GPU allocation estimate |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,048 | Cold | 1.884 s | 1.576 s | 32.4 tok/s | 3,076,532,468 bytes |
| 2,048 | Warm | 0.076 s | 0.006 s | 31.5 tok/s | 3,076,532,468 bytes |
| 4,096 | Cold | 1.861 s | 1.564 s | 29.5 tok/s | 3,152,229,169 bytes |
| 4,096 | Warm | 0.072 s | 0.004 s | 29.8 tok/s | 3,152,229,169 bytes |

The first cold 2K request took 4.125 s to first content. A cold request followed an explicit unload and an empty `/api/ps`; the filesystem cache was left in place. A warm request repeated the same prompt immediately, so it could reuse prompt state. Both context tests used a short prompt. They measure the configured window, leaving full-window processing and peak system memory unmeasured. The memory column comes from `/api/ps` (`size_vram`) and estimates the model allocation in unified memory.

## Offline check and reproduction

Launch a separate Ollama instance on loopback with `OLLAMA_NO_CLOUD=1` and existing cached weights. On macOS, apply this Seatbelt profile to the daemon and client:

```scheme
(version 1)
(allow default)
(deny network*)
(allow network-bind (local ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(allow network-outbound (remote ip "localhost:*"))
```

The loopback version request succeeded under that profile. A direct HTTP connection to a non-loopback IP failed. The separate daemon completed all 12 requests under the same policy using the cached model.

For each context, unload with `POST /api/generate` and `{"model":"qwen3.5:4b-q4_K_M","keep_alive":0}`, check that `GET /api/ps` is empty, then send this request twice to `POST /api/chat`:

```json
{
  "model": "qwen3.5:4b-q4_K_M",
  "messages": [
    {
      "role": "user",
      "content": "Напиши два короткі речення українською. Бібліотека в суботу відкриється о 10:00. Після 14:00 у залі буде тихе читання."
    }
  ],
  "stream": true,
  "think": false,
  "keep_alive": "2m",
  "options": {"num_ctx": 2048, "num_predict": 96, "seed": 41, "temperature": 0}
}
```

Use 4096 for the second context and repeat both pairs three times. One response was “Бібліотека відкривається в суботу о 10:00. Після 14:00 у читальні почне діяти режим тихого читання.”

## Modifying weights on Apple Silicon

Wave completed two trials and a merged export on the cached tiny Gemma 3 fixture with `device_map = "mps"` and `dtypes = ["float16"]`. With PyTorch 2.14.1, the Transformers async loader crashed while moving weights to Metal. Set these variables before starting Wave:

```sh
export HF_DEACTIVATE_ASYNC_LOAD=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Use the same environment for optimization and export. Wave reduces MPS residual batches on the CPU in float64. The full-precision Qwen3.5 4B trial on the 16 GiB Mac loaded its weights but drove swap usage to about 18 GiB during the first generation. The trial was stopped. The offline GGUF inference measurements above still apply to the quantized stock model.
