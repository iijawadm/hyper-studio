"""FastAPI server and WebSocket hub for Hyper Studio."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFilter

from . import __version__
from .comfy_client import ComfyClient, validate_comfy_url
from .workflows import (
    ASPECT_RATIOS,
    DEFAULT_QWEN_CLIP,
    DEFAULT_QWEN_UNET,
    DEFAULT_QWEN_VAE,
    DEFAULT_SAMPLERS,
    DEFAULT_SCHEDULERS,
    MAX_CFG,
    MAX_DENOISE,
    MAX_STEPS,
    MIN_CFG,
    MIN_DENOISE,
    MIN_STEPS,
    apply_denoise_sigmas,
    build_qwen21_graph,
    build_standard_graph,
    build_turbo_sigmas,
    make_bw_mask_rgb,
    make_magenta_guide,
)


def _resolve_base_dir() -> Path:
    return Path.cwd() if not (Path(__file__).resolve().parent.parent / "static").is_dir() else Path(__file__).resolve().parent.parent


def _resolve_static_dir() -> Path:
    source_static = Path(__file__).resolve().parent.parent / "static"
    if source_static.is_dir():
        return source_static
    share_static = Path(sys.prefix) / "share" / "hyper-studio" / "static"
    if share_static.is_dir():
        return share_static
    return source_static


BASE_DIR = _resolve_base_dir()
STATIC_DIR = _resolve_static_dir()
CONFIG_FILE = BASE_DIR / "config.json"
OUTPUT_DIR = Path(os.environ.get("HYPER_OUTPUT_DIR", str(BASE_DIR / "outputs"))).expanduser().resolve()
HISTORY_FILE = OUTPUT_DIR / "history.json"


def _load_comfy_url() -> str:
    env_url = os.environ.get("COMFY_URL")
    if env_url:
        try:
            return validate_comfy_url(env_url)
        except ValueError:
            pass
    if CONFIG_FILE.is_file():
        try:
            cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and cfg.get("comfy_url"):
                return validate_comfy_url(str(cfg["comfy_url"]))
        except Exception:
            pass
    return "http://127.0.0.1:8188"


def _save_comfy_url(url: str) -> str:
    normalized = validate_comfy_url(url)
    CONFIG_FILE.write_text(
        json.dumps({"comfy_url": normalized}, indent=2) + "\n",
        encoding="utf-8",
    )
    return normalized


_comfy_url: str = _load_comfy_url()

app = FastAPI(title="Hyper Studio", version=__version__)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Server-side job state (survives browser refreshes and theme switches)
STATE: dict[str, Any] = {
    "status": "idle",  # idle | running | done | error | cancelled
    "job_id": None,
    "prompt_id": None,
    "stage": "Ready",
    "pct": 0,
    "step": 0,
    "max_steps": 20,
    "elapsed_s": 0.0,
    "eta_s": None,
    "prompt": "",
    "engine": "standard",
    "mode": "",
    "seed": None,
    "steps": 20,
    "cfg": 7.0,
    "denoise": 1.0,
    "error": None,
    "last_image": None,
    "started_at": None,
}
_clients: set[WebSocket] = set()
_job_task: asyncio.Task | None = None
_cancel_requested = False


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_filename(filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = (OUTPUT_DIR / filename).resolve()
    if path.parent != OUTPUT_DIR:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return path


def _load_history() -> list[dict[str, Any]]:
    _ensure_output_dir()
    records: list[dict[str, Any]] = []
    if HISTORY_FILE.is_file():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                records = [
                    r
                    for r in data
                    if isinstance(r, dict)
                    and r.get("filename")
                    and (OUTPUT_DIR / str(r["filename"])).is_file()
                ]
        except Exception:
            records = []

    known = {r["filename"] for r in records}
    extras = sorted(
        (p for p in OUTPUT_DIR.glob("*.png") if p.name not in known),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in extras:
        records.append(
            {
                "filename": p.name,
                "url": f"/outputs/{p.name}",
                "prompt": "",
                "engine": "",
                "mode": "Saved Output",
                "seed": None,
                "elapsed_s": None,
                "created_at": datetime.fromtimestamp(p.stat().st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        )
    return records[:120]


def _save_history_entry(entry: dict[str, Any]) -> None:
    _ensure_output_dir()
    records = [r for r in _load_history() if r.get("filename") != entry["filename"]]
    records.insert(0, entry)
    HISTORY_FILE.write_text(
        json.dumps(records[:120], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _delete_history_entry(filename: str) -> None:
    if not HISTORY_FILE.is_file():
        return
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            kept = [r for r in data if isinstance(r, dict) and r.get("filename") != filename]
            HISTORY_FILE.write_text(
                json.dumps(kept[:120], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    except Exception:
        pass


def _snapshot_state() -> dict[str, Any]:
    snap = dict(STATE)
    if snap["status"] == "running" and snap["started_at"]:
        snap["elapsed_s"] = round(time.monotonic() - snap["started_at"], 1)
    snap.pop("started_at", None)
    return snap


async def _broadcast() -> None:
    if not _clients:
        return
    payload = json.dumps({"type": "state", "state": _snapshot_state()})
    dead: list[WebSocket] = []
    for ws in list(_clients):
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _clients.discard(ws)


def _decode_data_url(data_url: str) -> Image.Image:
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw))


def _req_float(req: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    raw = req.get(key)
    try:
        val = float(raw) if raw is not None and raw != "" else float(default)
    except (TypeError, ValueError):
        val = float(default)
    if not math.isfinite(val):
        val = float(default)
    return max(lo, min(hi, val))


def _req_int(req: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    raw = req.get(key)
    try:
        val = int(round(float(raw))) if raw is not None and raw != "" else int(default)
    except (TypeError, ValueError):
        val = int(default)
    return max(lo, min(hi, val))


async def _run_job(req: dict[str, Any]) -> None:
    global _cancel_requested
    _cancel_requested = False
    t0 = time.monotonic()
    job_id = uuid.uuid4().hex[:10]
    client_id = uuid.uuid4().hex
    client = ComfyClient(_comfy_url)

    engine = str(req.get("engine") or "standard").strip().lower()
    if engine not in ("standard", "qwen21_turbo"):
        engine = "standard"

    prompt = str(req.get("prompt") or "").strip()
    negative_prompt = str(req.get("negative_prompt") or "").strip()
    aspect = str(req.get("aspect_ratio") or "1:1")
    width, height = ASPECT_RATIOS.get(aspect, (1024, 1024))

    random_seed = bool(req.get("random_seed", True))
    raw_seed = req.get("seed")
    if random_seed or raw_seed in (None, "", -1):
        seed_used = random.randint(0, 2**31 - 1)
    else:
        try:
            seed_used = max(0, int(raw_seed))
        except (TypeError, ValueError):
            seed_used = random.randint(0, 2**31 - 1)

    edit_res = _req_int(req, "edit_resolution", 1024, 512, 1536)
    strict_lock = bool(req.get("strict_mask_lock", True))
    feather = _req_int(req, "mask_feather", 14, 0, 48)

    default_steps = 8 if engine == "qwen21_turbo" else 20
    default_cfg = 1.0 if engine == "qwen21_turbo" else 7.0
    steps_req = _req_int(req, "steps", default_steps, MIN_STEPS, MAX_STEPS)
    cfg_val = round(_req_float(req, "cfg", default_cfg, MIN_CFG, MAX_CFG), 2)
    denoise_val = round(_req_float(req, "denoise", 1.0, MIN_DENOISE, MAX_DENOISE), 2)
    sampler_name = str(req.get("sampler_name") or "euler").strip()
    scheduler = str(req.get("scheduler") or "normal").strip()

    sigmas_used = None
    steps_used = steps_req
    if engine == "qwen21_turbo":
        sigmas_used = apply_denoise_sigmas(build_turbo_sigmas(steps_req), denoise_val)
        steps_used = len(sigmas_used) - 1

    orig_data = req.get("image")
    mask_data = req.get("mask")
    orig_img: Image.Image | None = None
    mask_l: Image.Image | None = None
    mode_label = f"Create {width}x{height}"

    STATE.update(
        {
            "status": "running",
            "job_id": job_id,
            "prompt_id": None,
            "stage": "Preparing request...",
            "pct": 2,
            "step": 0,
            "max_steps": steps_used,
            "elapsed_s": 0.0,
            "eta_s": None,
            "prompt": prompt,
            "engine": engine,
            "mode": mode_label,
            "seed": seed_used,
            "steps": steps_used,
            "cfg": cfg_val,
            "denoise": denoise_val,
            "error": None,
            "started_at": t0,
        }
    )
    await _broadcast()

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360)) as session:
            orig_name: str | None = None
            mask_name: str | None = None
            effective_prompt = prompt

            if orig_data:
                orig_img = _decode_data_url(orig_data).convert("RGB")
                STATE.update({"stage": "Uploading source image to ComfyUI...", "pct": 5})
                await _broadcast()
                orig_name = await client.upload_pil(session, orig_img, "hs_orig")

                has_mask = False
                if mask_data:
                    raw_mask = _decode_data_url(mask_data).convert("RGBA")
                    if raw_mask.size != orig_img.size:
                        raw_mask = raw_mask.resize(orig_img.size, Image.Resampling.NEAREST)
                    alpha = np.array(raw_mask, dtype=np.uint8)[:, :, 3]
                    if int((alpha > 10).sum()) > 0:
                        has_mask = True
                        mask_bin = np.where(alpha > 10, 255, 0).astype(np.uint8)
                        mask_l = Image.fromarray(mask_bin, mode="L")

                if has_mask and mask_l is not None:
                    if engine == "qwen21_turbo":
                        guide_img = make_magenta_guide(orig_img, mask_l)
                        mask_name = await client.upload_pil(session, guide_img, "hs_guide")
                        effective_prompt = (
                            f"Edit image 1 ONLY inside the region highlighted in bright magenta in image 2: {prompt}. "
                            "Keep everything outside that highlighted region completely unchanged, preserving original "
                            "lighting, details, and background, with no magenta color remaining."
                        )
                        mode_label = f"Mask Inpaint ({edit_res}px)"
                    else:
                        bw_mask = make_bw_mask_rgb(mask_l)
                        mask_name = await client.upload_pil(session, bw_mask, "hs_mask")
                        mode_label = "Mask Inpaint"
                else:
                    mode_label = (
                        f"Image Edit ({edit_res}px)"
                        if engine == "qwen21_turbo"
                        else "Image-to-Image"
                    )

            STATE.update({"mode": mode_label, "stage": "Submitting workflow...", "pct": 8})
            await _broadcast()

            if engine == "qwen21_turbo":
                unet_name = str(req.get("unet_name") or DEFAULT_QWEN_UNET).strip()
                clip_name = str(req.get("clip_name") or DEFAULT_QWEN_CLIP).strip()
                vae_name = str(req.get("vae_name") or DEFAULT_QWEN_VAE).strip()
                graph = build_qwen21_graph(
                    prompt=effective_prompt,
                    negative_prompt=negative_prompt,
                    seed=seed_used,
                    width=width,
                    height=height,
                    unet_name=unet_name,
                    clip_name=clip_name,
                    vae_name=vae_name,
                    orig_server_name=orig_name,
                    guide_server_name=mask_name,
                    edit_resolution=edit_res,
                    sigmas=sigmas_used,
                    cfg=cfg_val,
                )
            else:
                ckpt_name = str(req.get("ckpt_name") or "").strip()
                if not ckpt_name:
                    discovered = await client.discover_models()
                    ckpts = discovered.get("checkpoints") or []
                    if not ckpts:
                        raise RuntimeError(
                            "No checkpoint found on ComfyUI. Select a model in the Inspector or switch engines."
                        )
                    ckpt_name = ckpts[0]
                graph = build_standard_graph(
                    ckpt_name=ckpt_name,
                    prompt=effective_prompt,
                    negative_prompt=negative_prompt,
                    seed=seed_used,
                    width=width,
                    height=height,
                    steps=steps_used,
                    cfg=cfg_val,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    denoise=denoise_val,
                    orig_server_name=orig_name,
                    mask_server_name=mask_name,
                )

            async with session.ws_connect(
                f"{client.ws_url}?clientId={client_id}", heartbeat=20
            ) as cws:
                async with session.post(
                    f"{client.base_url}/prompt",
                    json={"prompt": graph, "client_id": client_id},
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        raise RuntimeError(
                            f"ComfyUI rejected workflow ({resp.status}): {body[:400]}"
                        )
                    prompt_id = (await resp.json())["prompt_id"]

                STATE.update(
                    {
                        "prompt_id": prompt_id,
                        "stage": "Loading model & encoding prompt...",
                        "pct": 10,
                    }
                )
                await _broadcast()

                sampling_t0: float | None = None
                done = False
                exec_error: str | None = None

                async def _tick() -> None:
                    while STATE["status"] == "running" and STATE["job_id"] == job_id:
                        await asyncio.sleep(1.0)
                        if STATE["status"] == "running" and STATE["job_id"] == job_id:
                            await _broadcast()

                ticker = asyncio.create_task(_tick())
                try:
                    async for msg in cws:
                        if _cancel_requested:
                            break
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        data = json.loads(msg.data)
                        mtype = data.get("type")
                        mdata = data.get("data") or {}
                        mpid = mdata.get("prompt_id")
                        if mpid and mpid != prompt_id:
                            continue

                        if mtype == "executing":
                            node = mdata.get("node")
                            if node is None:
                                done = True
                                break
                            if node in ("1", "2", "3", "4", "5", "20", "21", "22", "23", "24"):
                                STATE.update(
                                    {
                                        "stage": "Encoding prompt & preparing latent...",
                                        "pct": max(STATE["pct"], 12),
                                    }
                                )
                            elif node == "11":
                                if sampling_t0 is None:
                                    sampling_t0 = time.monotonic()
                                STATE.update(
                                    {
                                        "stage": f"Sampling step 0/{steps_used}",
                                        "pct": max(STATE["pct"], 15),
                                    }
                                )
                            elif node == "12":
                                STATE.update(
                                    {
                                        "stage": "Decoding image (VAE)...",
                                        "pct": 94,
                                        "eta_s": 3.0,
                                    }
                                )
                            elif node == "13":
                                STATE.update(
                                    {
                                        "stage": "Saving image...",
                                        "pct": 97,
                                        "eta_s": 1.0,
                                    }
                                )
                            await _broadcast()

                        elif mtype == "progress":
                            val = int(mdata.get("value") or 0)
                            mx = max(1, int(mdata.get("max") or steps_used))
                            if sampling_t0 is None:
                                sampling_t0 = time.monotonic()
                            step_elapsed = time.monotonic() - sampling_t0
                            eta = (
                                round((step_elapsed / max(1, val)) * (mx - val), 1)
                                if val > 0
                                else None
                            )
                            pct = round(14 + (val / mx) * 78)
                            STATE.update(
                                {
                                    "stage": f"Step {val}/{mx}",
                                    "pct": min(92, pct),
                                    "step": val,
                                    "max_steps": mx,
                                    "eta_s": eta,
                                }
                            )
                            await _broadcast()

                        elif mtype == "progress_state":
                            nodes = mdata.get("nodes") or {}
                            n11 = nodes.get("11") or {}
                            if n11.get("state") == "running" and n11.get("max"):
                                val = int(n11.get("value") or 0)
                                mx = max(1, int(n11.get("max") or steps_used))
                                if sampling_t0 is None and val > 0:
                                    sampling_t0 = time.monotonic()
                                eta = None
                                if sampling_t0 and val > 0:
                                    eta = round(
                                        ((time.monotonic() - sampling_t0) / val)
                                        * (mx - val),
                                        1,
                                    )
                                pct = round(14 + (val / mx) * 78)
                                STATE.update(
                                    {
                                        "stage": f"Step {val}/{mx}",
                                        "pct": min(92, pct),
                                        "step": val,
                                        "max_steps": mx,
                                        "eta_s": eta,
                                    }
                                )
                                await _broadcast()

                        elif mtype == "execution_error":
                            exec_error = str(mdata.get("exception_message") or mdata)
                            break
                finally:
                    ticker.cancel()

                if _cancel_requested:
                    STATE.update(
                        {
                            "status": "cancelled",
                            "stage": "Cancelled",
                            "pct": 0,
                            "eta_s": None,
                            "started_at": None,
                        }
                    )
                    await _broadcast()
                    return
                if exec_error:
                    raise RuntimeError(exec_error)
                if not done:
                    raise RuntimeError("Lost WebSocket connection to ComfyUI during generation.")

            STATE.update({"stage": "Fetching result...", "pct": 98, "eta_s": 1.0})
            await _broadcast()
            raw_bytes = await client.fetch_history_image(session, prompt_id)

        res_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if orig_img is not None and mask_l is not None and strict_lock:
            if res_img.size != orig_img.size:
                res_img = res_img.resize(orig_img.size, Image.Resampling.LANCZOS)
            soft_mask = mask_l.resize(orig_img.size, Image.Resampling.NEAREST)
            if feather > 0:
                soft_mask = soft_mask.filter(
                    ImageFilter.GaussianBlur(radius=float(feather))
                )
            res_img = Image.composite(res_img, orig_img, soft_mask)

        _ensure_output_dir()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"hyper_{stamp}_{seed_used}.png"
        out_path = OUTPUT_DIR / filename
        res_img.save(out_path, format="PNG")
        elapsed = round(time.monotonic() - t0, 1)

        entry = {
            "filename": filename,
            "url": f"/outputs/{filename}",
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "engine": engine,
            "mode": mode_label,
            "seed": seed_used,
            "steps": steps_used,
            "cfg": cfg_val,
            "denoise": denoise_val,
            "sampler_name": sampler_name if engine == "standard" else "euler",
            "scheduler": scheduler if engine == "standard" else "turbo",
            "elapsed_s": elapsed,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        _save_history_entry(entry)

        STATE.update(
            {
                "status": "done",
                "stage": f"Complete in {elapsed:.1f}s",
                "pct": 100,
                "step": STATE.get("max_steps", steps_used),
                "elapsed_s": elapsed,
                "eta_s": 0.0,
                "last_image": entry,
                "error": None,
                "started_at": None,
            }
        )
        await _broadcast()

    except Exception as exc:
        STATE.update(
            {
                "status": "error",
                "stage": "Error",
                "pct": 0,
                "eta_s": None,
                "error": str(exc),
                "started_at": None,
            }
        )
        await _broadcast()


@app.get("/")
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=500, detail="Frontend assets not found.")
    return FileResponse(index_path, headers={"Cache-Control": "no-cache"})


@app.get("/api/state")
async def api_state() -> JSONResponse:
    return JSONResponse(_snapshot_state())


@app.get("/api/config")
async def api_get_config() -> JSONResponse:
    return JSONResponse({"comfy_url": _comfy_url, "version": __version__})


@app.post("/api/config")
async def api_set_config(req: dict[str, Any]) -> JSONResponse:
    global _comfy_url
    raw_url = str(req.get("comfy_url") or "")
    try:
        saved = _save_comfy_url(raw_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _comfy_url = saved

    try:
        health = await ComfyClient(_comfy_url).get_health(timeout_s=4.0)
    except Exception as exc:
        health = {"ok": False, "comfy_url": _comfy_url, "error": str(exc)}
    return JSONResponse({"ok": True, "comfy_url": _comfy_url, "health": health})


@app.get("/api/health")
async def api_health() -> JSONResponse:
    try:
        data = await ComfyClient(_comfy_url).get_health(timeout_s=5.0)
        return JSONResponse(data)
    except Exception as exc:
        return JSONResponse(
            {"ok": False, "comfy_url": _comfy_url, "error": str(exc)}
        )


@app.get("/api/models")
async def api_models() -> JSONResponse:
    try:
        data = await ComfyClient(_comfy_url).discover_models(timeout_s=6.0)
        return JSONResponse(data)
    except Exception as exc:
        return JSONResponse(
            {
                "connected": False,
                "comfy_url": _comfy_url,
                "error": str(exc),
                "checkpoints": [],
                "unets": [],
                "clips": [],
                "vaes": [],
                "samplers": list(DEFAULT_SAMPLERS),
                "schedulers": list(DEFAULT_SCHEDULERS),
                "qwen21_available": False,
                "recommended_engine": "standard",
            }
        )


@app.get("/api/outputs")
async def api_outputs() -> JSONResponse:
    return JSONResponse({"items": _load_history()})


@app.get("/outputs/{filename}")
async def serve_output(filename: str) -> FileResponse:
    path = _safe_filename(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Output not found.")
    return FileResponse(path, media_type="image/png")


@app.delete("/api/outputs/{filename}")
async def delete_output(filename: str) -> JSONResponse:
    path = _safe_filename(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Output not found.")
    path.unlink()
    _delete_history_entry(filename)
    return JSONResponse({"ok": True, "deleted": filename})


@app.post("/api/generate")
async def api_generate(req: dict[str, Any]) -> JSONResponse:
    global _job_task
    prompt = str(req.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if STATE["status"] == "running" and _job_task and not _job_task.done():
        raise HTTPException(status_code=409, detail="A generation is already running.")
    _job_task = asyncio.create_task(_run_job(req))
    return JSONResponse({"ok": True, "state": _snapshot_state()})


@app.post("/api/cancel")
async def api_cancel() -> JSONResponse:
    global _cancel_requested
    _cancel_requested = True
    try:
        await ComfyClient(_comfy_url).interrupt()
    except Exception:
        pass
    return JSONResponse({"ok": True})


@app.post("/api/open-outputs")
async def api_open_outputs() -> JSONResponse:
    _ensure_output_dir()
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(OUTPUT_DIR))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(
                ["open", str(OUTPUT_DIR)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            subprocess.Popen(
                ["xdg-open", str(OUTPUT_DIR)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception as exc:
        return JSONResponse(
            {"ok": False, "path": str(OUTPUT_DIR), "error": str(exc)}, status_code=500
        )
    return JSONResponse({"ok": True, "path": str(OUTPUT_DIR)})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    _clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "state", "state": _snapshot_state()}))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _clients.discard(ws)


def main() -> None:
    global _comfy_url
    parser = argparse.ArgumentParser(description="Run Hyper Studio web UI for ComfyUI.")
    parser.add_argument(
        "--host",
        default=os.environ.get("STUDIO_HOST", "127.0.0.1"),
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("STUDIO_PORT", "7860")),
        help="Port to serve the web UI on (default: 7860).",
    )
    parser.add_argument(
        "--comfy-url",
        default=None,
        help="Optional ComfyUI server URL override (e.g. http://127.0.0.1:8188).",
    )
    args = parser.parse_args()

    if args.comfy_url:
        _comfy_url = validate_comfy_url(args.comfy_url)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
