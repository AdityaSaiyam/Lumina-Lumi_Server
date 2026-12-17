# Lumina voice server

## Run on a Linux GPU pod

Start with a Python 3.11 GPU image. For NVIDIA acceleration, the pod needs a visible NVIDIA GPU, a CUDA-enabled PyTorch installation and CUDA 12 cuBLAS and cuDNN 9 libraries accessible to CTranslate2 (Whisper). Install the system package `espeak-ng` for speech synthesis. Allow outbound access for model and voice downloads on first startup and for Groq requests.

1. Clone this repository and enter its directory.
2. Set `GROQ_API_KEY` and `NGROK_AUTHTOKEN` in the pod's environment or secret manager. An existing ngrok agent configuration or `NGROK_TOKEN` also works.
3. Install the Python dependencies and start the server.

   ```bash
   python -m pip install -r requirements.txt
   python Server.py
   ```

After model warmup, the server opens an ngrok tunnel to its listening port. The client WebSocket URL is `wss://countable-harmless-craftily.ngrok-free.dev/ws`. The log also prints the public `/ping` URL for a health check.

## Configuration

| Environment variable | Purpose |
| --- | --- |
| `HOST`, `PORT` | Bind address and port, defaulting to `0.0.0.0` and `8000`. |
| `STT_DEVICE`, `STT_COMPUTE_TYPE` | Whisper defaults to automatic CUDA/CPU selection and the backend's default precision. Set `cuda` and `float16` to require NVIDIA acceleration. Whisper can run on CPU on other GPU platforms. |
| `HF_HOME` | Set to a writable persistent volume to reuse downloaded Hugging Face models across pod restarts. |
| `XDG_CACHE_HOME` | Parent directory for the tool index, defaulting to `~/.cache`. |
| `RTE_MODEL_PATH` | Optional fastText model path when realtime intent detection is enabled. Defaults to `rte.bin` in the working directory. |
| `WEATHER_API_KEY`, `TAVILY_API_KEY` | Optional keys for weather and web search. |
| `NGROK_AUTHTOKEN`, `NGROK_TOKEN` | ngrok agent credentials. The server uses the configured agent credentials when both are unset. |
| `ENABLE_NGROK` | Tunneling is enabled by default. Set to `0` for direct or pod-proxy access only. |

Kaggle notebooks can continue using Kaggle Secrets for API keys and the tunnel token. In a notebook, run `from Server import main_async` and then `await main_async()`.
