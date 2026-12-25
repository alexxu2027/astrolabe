"""The live demo: open http://127.0.0.1:8770, choose a photo, get a map and a "why". See docs/plan_demo.md.

Listens on this computer only. Nothing about a photo is stored or logged.

Usage: uv run --extra demo --extra priors --extra clues --extra train python scripts/serve.py [--device cuda]
"""

import argparse

import torch
import uvicorn

from astrolabe.demo import make_app
from astrolabe.live import Live


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=5, help="processor threads for the models")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    print("loading the models, about a minute", flush=True)
    live = Live(a.device)
    print(f"ready: http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(make_app(live.answer), host="127.0.0.1", port=a.port, access_log=False, log_level="warning", server_header=False)


if __name__ == "__main__":
    main()
