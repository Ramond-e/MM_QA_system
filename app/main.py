"""HTTP API and the static frontend for the multimodal QA service."""

import base64
import io
import json
import math
import os

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from app.config import Config
from app.core.citation import check
from app.core.clock import Clock
from app.core.encoder import load_encoder
from app.core.evidence_store import load_store
from app.core.generator import Generator
from app.core.hopfield import ModernHopfield
from app.core.intent import IntentPerceptron
from app.core.memory import MemoryDynamics
from app.core.pipeline import Pipeline
from app.core.saliency import SpatialSaliency

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP_DIM = 512

cfg = Config(os.path.join(ROOT, ".env"))
clock = Clock()
intent = IntentPerceptron.load(os.path.join(ROOT, "data", "intent.npz"))
store = load_store(os.path.join(ROOT, "data", "knowledge.json"), CLIP_DIM)
encoder = load_encoder(cfg.clip_model, cfg.device)
saliency = SpatialSaliency()
hopfield = ModernHopfield(cfg.hopfield_beta, cfg.hopfield_iters)
memory = MemoryDynamics(cfg.forget_lambda)
generator = Generator(cfg)
pipeline = Pipeline(
    cfg, intent, store, encoder, saliency, hopfield, memory, generator, clock,
)

app = FastAPI(title="类脑学习-遗忘多模态问答系统")


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store"
    return response


def b64_gray(saliency_map):
    heat = cv2.applyColorMap((np.clip(saliency_map, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    ok, buf = cv2.imencode(".png", heat)
    if not ok:
        return ""
    return base64.b64encode(buf).decode()


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if key != "sal"}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return clean(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    return value


def attach_visual(payload, vis):
    if not vis:
        return payload
    body = clean(vis)
    if "sal" in vis:
        body["sal_b64"] = b64_gray(vis["sal"])
    payload["vis"] = body
    return payload


def sse(event, data):
    return "event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))


class ClockIn(BaseModel):
    dt: float


class IntentIn(BaseModel):
    text: str


@app.get("/health")
def health():
    return {
        "device": cfg.device,
        "encoder": bool(getattr(encoder, "ready", False)),
        "encoder_error": getattr(encoder, "reason", ""),
        "ollama": generator.ping(),
        "model": cfg.local_model,
        "n": store.n,
        "now": clock.now,
        "forget_lambda": cfg.forget_lambda,
        "forget_thr": cfg.forget_thr,
    }


@app.post("/intent")
def post_intent(body: IntentIn):
    label, conf = intent.predict(body.text)
    return {"label": label, "conf": conf, "cues": intent.explain(body.text)}


@app.get("/imgfile")
def imgfile(path: str):
    safe = os.path.join(ROOT, "data", "images", os.path.basename(path or ""))
    if not os.path.isfile(safe):
        raise HTTPException(404, "图片不存在")
    return FileResponse(safe)


@app.post("/clock/advance")
def advance(body: ClockIn):
    clock.advance(body.dt)
    return {"now": clock.now}


@app.get("/clock")
def get_clock():
    return {"now": clock.now}


@app.post("/reset")
def reset_all():
    store.clear()
    clock.reset()
    folder = os.path.join(ROOT, "data", "images")
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                os.remove(path)
    return {"n": store.n, "now": clock.now}


@app.get("/memory")
def get_memory():
    strengths = memory.strengths(store, clock.now)
    return {
        "now": clock.now,
        "forget_lambda": cfg.forget_lambda,
        "forget_thr": cfg.forget_thr,
        "items": [
            {
                "id": row["id"],
                "text": row["text"],
                "image_path": row.get("image_path"),
                "t_create": row["t_create"],
                "t_rehearse": row.get("t_rehearse"),
                "strength": float(strengths[i]),
            }
            for i, row in enumerate(store.rows)
        ],
    }


@app.post("/seed")
def post_seed():
    if not getattr(encoder, "ready", False):
        raise HTTPException(503, getattr(encoder, "reason", "图文编码器不可用"))
    from app.seed_demo import seed_into
    added = seed_into(pipeline)
    return {"added": added, "n": store.n}


@app.post("/chat")
async def chat(
    text: str = Form(...),
    force: str = Form(""),
    image: UploadFile = File(None),
):
    pil = None
    if image is not None and image.filename:
        try:
            raw = await image.read()
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            def bad_image():
                yield sse("error", {"hint": "图片无法读取：%s" % exc})
            return StreamingResponse(bad_image(), media_type="text/event-stream")

    forced = force if force in ("teach", "query") else None

    def gen():
        try:
            result = pipeline.handle(text, pil, force=forced)
        except Exception as exc:
            yield sse("error", {"hint": str(exc)})
            return
        timing = result.get("timing") or {}
        if result.get("empty"):
            payload = {"hint": result["hint"], "timing": timing}
            if result.get("viz"):
                viz = clean(result["viz"])
                if "sal" in result["viz"]:
                    viz["sal_b64"] = b64_gray(result["viz"]["sal"])
                payload["viz"] = viz
            yield sse("empty", payload)
            return
        if result.get("action") == "learned":
            payload = {"n": result["n"], "timing": timing}
            attach_visual(payload, result.get("vis") or {})
            yield sse("learned", payload)
            return
        if result.get("open"):
            viz = clean(result.get("viz") or {})
            viz["open"] = True
            viz["timing"] = timing
            if "sal" in (result.get("viz") or {}):
                viz["sal_b64"] = b64_gray(result["viz"]["sal"])
            yield sse("viz", viz)
            try:
                for piece in result["stream"]:
                    yield sse("token", {"d": piece})
            except Exception as exc:
                yield sse("error", {"hint": str(exc)})
                return
            yield sse("done", {"open": True})
            return
        viz = clean(result["viz"])
        viz["chosen"] = clean(result["chosen"])
        viz["timing"] = timing
        if "sal" in result["viz"]:
            viz["sal_b64"] = b64_gray(result["viz"]["sal"])
        yield sse("viz", viz)
        parts = []
        try:
            for piece in result["stream"]:
                parts.append(piece)
                yield sse("token", {"d": piece})
        except Exception as exc:
            yield sse("error", {"hint": str(exc)})
            return
        yield sse("done", {"citation": check("".join(parts))})

    return StreamingResponse(gen(), media_type="text/event-stream")


frontend_dir = os.path.join(ROOT, "frontend")
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
