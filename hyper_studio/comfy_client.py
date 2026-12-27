"""Async ComfyUI REST & WebSocket client helpers."""

from __future__ import annotations

import asyncio
import io
import uuid
from typing import Any
from urllib.parse import urlparse

import aiohttp
from PIL import Image

from .workflows import DEFAULT_SCHEDULERS, DEFAULT_SAMPLERS


def validate_comfy_url(url: str) -> str:
    """Validate and normalize a ComfyUI HTTP/HTTPS base URL."""
    cleaned = (url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("ComfyUI URL must start with http:// or https:// and include a host.")
    return cleaned


def _extract_choice_list(node_info: dict[str, Any], node_name: str, field_name: str) -> list[str]:
    node = node_info.get(node_name)
    if not isinstance(node, dict):
        return []
    req = (node.get("input") or {}).get("required") or {}
    spec = req.get(field_name)
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return [str(item) for item in spec[0]]
    return []


class ComfyClient:
    """Thin async client for a ComfyUI server."""

    def __init__(self, base_url: str) -> None:
        self.base_url = validate_comfy_url(base_url)

    @property
    def ws_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://") :] + "/ws"
        return "ws://" + self.base_url[len("http://") :] + "/ws"

    async def get_health(self, timeout_s: float = 5.0) -> dict[str, Any]:
        """Probe ComfyUI /api/system_stats and return GPU metadata."""
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"{self.base_url}/api/system_stats") as resp:
                resp.raise_for_status()
                data = await resp.json()
        devices = data.get("devices") or []
        gpu = str(devices[0].get("name", "GPU")) if devices else "CPU / Unknown"
        vram_gb = (
            round(float(devices[0].get("vram_total", 0)) / (1024**3), 1)
            if devices
            else 0.0
        )
        return {
            "ok": True,
            "comfy_url": self.base_url,
            "gpu": gpu,
            "vram_gb": vram_gb,
        }

    async def _fetch_object_info(
        self, session: aiohttp.ClientSession, node_name: str
    ) -> dict[str, Any]:
        try:
            async with session.get(f"{self.base_url}/api/object_info/{node_name}") as resp:
                if resp.status != 200:
                    return {}
                data = await resp.json()
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    async def discover_models(self, timeout_s: float = 6.0) -> dict[str, Any]:
        """Concurrently discover installed checkpoints, UNETs, CLIPs, VAEs, and samplers."""
        node_names = (
            "CheckpointLoaderSimple",
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "KSampler",
            "TextEncodeQwenImage21",
        )
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            results = await asyncio.gather(
                *(self._fetch_object_info(session, name) for name in node_names)
            )

        info: dict[str, Any] = {}
        for chunk in results:
            info.update(chunk)

        if not info:
            raise RuntimeError("Could not read /api/object_info from ComfyUI.")

        checkpoints = _extract_choice_list(info, "CheckpointLoaderSimple", "ckpt_name")
        unets = _extract_choice_list(info, "UNETLoader", "unet_name")
        clips = _extract_choice_list(info, "CLIPLoader", "clip_name")
        vaes = _extract_choice_list(info, "VAELoader", "vae_name")
        samplers = _extract_choice_list(info, "KSampler", "sampler_name") or list(DEFAULT_SAMPLERS)
        schedulers = _extract_choice_list(info, "KSampler", "scheduler") or list(DEFAULT_SCHEDULERS)

        qwen21_available = "TextEncodeQwenImage21" in info
        has_qwen_unet = any("qwen" in u.lower() for u in unets)
        recommended_engine = (
            "qwen21_turbo"
            if (qwen21_available and has_qwen_unet and not checkpoints)
            else "standard"
        )

        return {
            "connected": True,
            "comfy_url": self.base_url,
            "checkpoints": checkpoints,
            "unets": unets,
            "clips": clips,
            "vaes": vaes,
            "samplers": samplers,
            "schedulers": schedulers,
            "qwen21_available": qwen21_available,
            "recommended_engine": recommended_engine,
        }

    async def upload_pil(
        self, session: aiohttp.ClientSession, img: Image.Image, prefix: str
    ) -> str:
        """Upload a PIL image as PNG to ComfyUI's input directory."""
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = aiohttp.FormData()
        data.add_field(
            "image",
            buf.getvalue(),
            filename=f"{prefix}_{uuid.uuid4().hex[:8]}.png",
            content_type="image/png",
        )
        data.add_field("overwrite", "true")
        async with session.post(
            f"{self.base_url}/upload/image",
            data=data,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            resp.raise_for_status()
            info = await resp.json()
        sub = info.get("subfolder", "")
        return f"{sub}/{info['name']}" if sub else info["name"]

    async def interrupt(self) -> None:
        """Request interruption of the currently running ComfyUI job."""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
            await session.post(f"{self.base_url}/interrupt")

    async def fetch_history_image(
        self, session: aiohttp.ClientSession, prompt_id: str, retries: int = 15
    ) -> bytes:
        """Fetch the first generated image for a completed ComfyUI prompt_id."""
        out_meta: dict[str, Any] | None = None
        for _ in range(retries):
            async with session.get(f"{self.base_url}/history/{prompt_id}") as resp:
                if resp.status == 200:
                    hist = await resp.json()
                    entry = hist.get(prompt_id) or {}
                    for nout in (entry.get("outputs") or {}).values():
                        imgs = nout.get("images") or []
                        if imgs:
                            out_meta = imgs[0]
                            break
            if out_meta:
                break
            await asyncio.sleep(0.5)

        if not out_meta:
            raise RuntimeError("Generation completed, but ComfyUI returned no output image.")

        params = {
            "filename": out_meta["filename"],
            "subfolder": out_meta.get("subfolder", ""),
            "type": out_meta.get("type", "output"),
        }
        async with session.get(f"{self.base_url}/view", params=params) as resp:
            resp.raise_for_status()
            return await resp.read()
