"""
CLI Entry Point to Launch the ACD-MMKTv3 Interactive Academic Visualization Web Server.

Usage:
    conda run -n kt-research-env python scripts/run_visualization.py --port 8000
    conda run -n kt-research-env python scripts/run_visualization.py --host 127.0.0.1 --port 8000 --preload
"""

import argparse
import os
import sys

import uvicorn

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from visualization.server import app, runtime


def parse_args() -> argparse.Namespace:
    """Parse server host, port, and preload flags."""
    parser = argparse.ArgumentParser(description="Launch ACD-MMKTv3 Fold-0 Web Visualization Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind TCP port (default: 8000)")
    parser.add_argument("--preload", action="store_true", help="Preload both Eedi and XES3G5M engines on startup")
    return parser.parse_args()


def main() -> None:
    """Optionally preload datasets and run the FastAPI app via Uvicorn."""
    args = parse_args()
    if args.preload:
        print("Preloading Eedi and XES3G5M Fold-0 engines...", flush=True)
        runtime.preload_all()
        print("Preload complete.", flush=True)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
