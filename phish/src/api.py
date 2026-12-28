"""
Phish360 — FastAPI backend.

Exposes the inference engine over HTTP for the browser extension and dashboard.

Endpoints
---------
POST /analyse          Analyse a URL
GET  /history          Retrieve analysis history
DELETE /history        Clear history
GET  /health           Health check
GET  /config           Get monitoring config
PUT  /config           Update monitoring config
GET  /stats            Detection statistics
"""
from __future__ import annotations

import datetime
import json
import threading
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .schemas import (
    AnalysisRequest,
    AnalysisResponse,
    HistoryRecord,
    ModelType,
    MonitoringConfig,
    Prediction,
    RiskLevel,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_history()
    _load_config()
    # Warm the model up in the background so the *first* real navigation isn't
    # the one that pays the (multi-second) checkpoint-loading cost.
    threading.Thread(target=_warmup_models, daemon=True, name="phish360-warmup").start()
    yield

app = FastAPI(
    title="Phish360 Monitoring API",
    description="Local phishing detection inference backend.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(    CORSMiddleware,
    allow_origins=["*"],       # Extension and dashboard are local
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# State (in-memory, persisted to JSON on disk)
# ---------------------------------------------------------------------------

HISTORY_FILE = Path("models/history.json")
CONFIG_FILE  = Path("models/monitoring_config.json")
MODELS_DIR   = Path("models/checkpoints")

_history: List[HistoryRecord] = []
_config: MonitoringConfig = MonitoringConfig()
_engine = None   # Lazy-loaded InferenceEngine
_engine_lock = threading.Lock()


def _load_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from .inference import InferenceEngine
                _engine = InferenceEngine(models_dir=str(MODELS_DIR))
    return _engine


def _warmup_models() -> None:
    """
    Load the default (Early Fusion) pathway and run one throwaway prediction so
    the first real request is fast.  Runs in a daemon thread; failures are
    swallowed because warming up is purely an optimisation.
    """
    try:
        # Nothing to warm up when the checkpoints aren't present (e.g. tests).
        if not (MODELS_DIR / "early_fusion_best.pth").exists():
            return

        import base64
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (224, 224), (255, 255, 255)).save(buf, "PNG")
        shot = base64.b64encode(buf.getvalue()).decode()

        engine = _load_engine()
        engine.predict(
            url="https://warmup.invalid/",
            html="<html><body>warmup</body></html>",
            screenshot_b64=shot,
        )
    except Exception:
        pass


def _load_history() -> None:
    global _history
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE) as f:
                data = json.load(f)
            _history = [HistoryRecord(**r) for r in data]
        except Exception:
            _history = []


def _save_history() -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "w") as f:
        json.dump([r.model_dump() for r in _history], f, indent=2)


def _load_config() -> None:
    global _config
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE) as f:
                _config = MonitoringConfig(**json.load(f))
        except Exception:
            pass


def _save_config() -> None:
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(_config.model_dump(), f, indent=2)


# ---------------------------------------------------------------------------
# Rate limiting (simple in-memory counter)
# ---------------------------------------------------------------------------

import time
from contextlib import asynccontextmanager
from collections import defaultdict

_request_counts: dict = defaultdict(list)
RATE_LIMIT_WINDOW = 60   # seconds
RATE_LIMIT_MAX    = 60   # requests per window


def _check_rate_limit(client_ip: str) -> bool:
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW
    _request_counts[client_ip] = [
        t for t in _request_counts[client_ip] if t > window_start
    ]
    if len(_request_counts[client_ip]) >= RATE_LIMIT_MAX:
        return False
    _request_counts[client_ip].append(now)
    return True


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")}


@app.post("/analyse", response_model=AnalysisResponse)
def analyse(request_body: AnalysisRequest, http_request: Request):
    """
    Analyse a URL for phishing.

    The URL is required. HTML and screenshot are optional — the modality
    router will select the best available pathway automatically.

    Declared as a sync endpoint so FastAPI runs the CPU-bound inference in its
    threadpool rather than blocking the event loop.
    """
    client_ip = http_request.client.host if http_request.client else "unknown"

    if not _check_rate_limit(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Max 60 requests per minute.",
        )

    # Validate inputs
    url = request_body.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="url must not be empty.")

    # Run inference
    try:
        engine = _load_engine()
        response = engine.predict(
            url=url,
            html=request_body.html,
            screenshot_b64=request_body.screenshot_b64,
            force_model=request_body.force_model,
        )
    except Exception as e:
        response = AnalysisResponse.error(url=url, reason=str(e))

    # Store in history (only real predictions)
    if response.status == "success" and response.prediction not in (
        Prediction.INSUFFICIENT_DATA,
        Prediction.ANALYSIS_ERROR,
    ):
        import tldextract
        try:
            ext = tldextract.extract(url)
            domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
        except Exception:
            domain = url[:50]

        record = HistoryRecord(
            id=str(uuid.uuid4()),
            url=url,
            domain=domain,
            timestamp=response.timestamp or datetime.datetime.utcnow().isoformat() + "Z",
            prediction=response.prediction,
            probability=response.probability,
            calibrated_probability=response.calibrated_probability,
            risk_level=response.risk_level,
            model_used=response.model_used,
            modalities_used=response.modalities_used,
            flagged=response.prediction == Prediction.PHISHING,
        )
        _history.insert(0, record)

        # Trim history
        if len(_history) > _config.max_history_entries:
            _history[:] = _history[: _config.max_history_entries]

        _save_history()

    return response


@app.get("/history", response_model=List[HistoryRecord])
async def get_history(limit: int = 50, offset: int = 0):
    """Return recent analysis history, newest first."""
    return _history[offset : offset + limit]


@app.delete("/history")
async def clear_history():
    global _history
    _history = []
    _save_history()
    return {"message": "History cleared."}


@app.get("/config", response_model=MonitoringConfig)
async def get_config():
    return _config


@app.put("/config", response_model=MonitoringConfig)
async def update_config(new_config: MonitoringConfig):
    global _config
    _config = new_config
    _save_config()
    return _config


@app.get("/stats")
async def get_stats():
    """Aggregated detection statistics."""
    total = len(_history)
    n_phishing   = sum(1 for r in _history if r.prediction == Prediction.PHISHING)
    n_legitimate = sum(1 for r in _history if r.prediction == Prediction.LEGITIMATE)
    n_flagged    = sum(1 for r in _history if r.flagged)

    risk_distribution = {
        "high":    sum(1 for r in _history if r.risk_level == RiskLevel.HIGH),
        "medium":  sum(1 for r in _history if r.risk_level == RiskLevel.MEDIUM),
        "low":     sum(1 for r in _history if r.risk_level == RiskLevel.LOW),
        "unknown": sum(1 for r in _history if r.risk_level == RiskLevel.UNKNOWN),
    }

    model_usage = {}
    for r in _history:
        key = r.model_used.value if r.model_used else "unknown"
        model_usage[key] = model_usage.get(key, 0) + 1

    recent_phishing = [
        r for r in _history[:20] if r.prediction == Prediction.PHISHING
    ]

    return {
        "total_analyses":     total,
        "phishing_detected":  n_phishing,
        "legitimate_detected": n_legitimate,
        "flagged":            n_flagged,
        "phishing_rate":      round(n_phishing / max(total, 1), 3),
        "risk_distribution":  risk_distribution,
        "model_usage":        model_usage,
        "recent_phishing":    [r.model_dump() for r in recent_phishing[:5]],
    }


# ---------------------------------------------------------------------------
# Entry point for direct execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=False)
