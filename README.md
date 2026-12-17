# Lumina voice server

## Run on a Linux GPU pod

Start with a Python 3.11 GPU image. For NVIDIA acceleration, the pod needs a visible NVIDIA GPU, a CUDA-enabled PyTorch installation and CUDA 12 cuBLAS and cuDNN 9 libraries accessible to CTranslate2 (Whisper). Install the system package `espeak-ng` for speech synthesis. Allow outbound access for model and voice downloads on first startup and for Groq requests.

1. Clone this repository and enter its directory.
2. Set `GROQ_API_KEY` in the pod's environment or secret manager.
3. Install the Python dependencies and start the server.

   ```bash
   python -m pip install -r requirements.txt
   python Server.py
   ```

Expose TCP port 8000 through the pod provider's HTTP proxy with WebSocket support. Once model warmup finishes, check `curl -f http://127.0.0.1:8000/ping`. Connect the client to `wss://<pod-host>/ws` when the proxy provides HTTPS.

## Configuration

| Environment variable | Purpose |
| --- | --- |
| `HOST`, `PORT` | Bind address and port, defaulting to `0.0.0.0` and `8000`. |
| `STT_DEVICE`, `STT_COMPUTE_TYPE` | Whisper defaults to automatic CUDA/CPU selection and the backend's default precision. Set `cuda` and `float16` to require NVIDIA acceleration. Whisper can run on CPU on other GPU platforms. |
| `HF_HOME` | Set to a writable persistent volume to reuse downloaded Hugging Face models across pod restarts. |
| `XDG_CACHE_HOME` | Parent directory for the tool index, defaulting to `~/.cache`. |
| `RTE_MODEL_PATH` | Optional fastText model path when realtime intent detection is enabled. Defaults to `rte.bin` in the working directory. |
| `WEATHER_API_KEY`, `TAVILY_API_KEY` | Optional keys for weather and web search. |
| `NGROK_TOKEN` | Enables a public tunnel when `pyngrok` is installed. Set `ENABLE_NGROK=1` to use an already configured ngrok agent instead. |

Kaggle notebooks can continue using Kaggle Secrets for API keys and the tunnel token. In a notebook, run `from Server import main_async` and then `await main_async()`.
