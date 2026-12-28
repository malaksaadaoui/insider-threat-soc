"""
Phish360 — Backend launcher.

Run from the project root:
    python start_backend.py

The API listens on http://127.0.0.1:8000
Interactive docs: http://127.0.0.1:8000/docs
"""
import sys
from pathlib import Path

# Ensure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

if __name__ == "__main__":
    import uvicorn

    print("=" * 55)
    print("  Phish360 Inference Backend")
    print("  API:  http://127.0.0.1:8000")
    print("  Docs: http://127.0.0.1:8000/docs")
    print("=" * 55)
    print()
    print("Make sure model checkpoints are in models/checkpoints/")
    print("before making prediction requests.\n")

    uvicorn.run(
        "src.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )
