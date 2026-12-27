"""ComfyUI workflow graph builders for Hyper Studio."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from PIL import Image

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "3:2": (1248, 832),
    "2:3": (832, 1248),
}

DEFAULT_SAMPLERS: list[str] = [
    "euler",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_sde",
    "uni_pc",
    "ddim",
]

DEFAULT_SCHEDULERS: list[str] = [
    "normal",
    "karras",
    "exponential",
    "sgm_uniform",
    "simple",
    "beta",
]

DEFAULT_QWEN_UNET = os.environ.get(
    "HYPER_QWEN_UNET", "qwen_image_2.1_turbo_int8_convrot.safetensors"
)
DEFAULT_QWEN_CLIP = os.environ.get(
    "HYPER_QWEN_CLIP", "qwen3vl_8b_int8_convrot.safetensors"
)
DEFAULT_QWEN_VAE = os.environ.get(
    "HYPER_QWEN_VAE", "qwen_image_2.1_vae_bf16.safetensors"
)

TURBO_ANCHORS: list[float] = [
    1.0,
    0.978453,
    0.95418,
    0.926626,
    0.89508,
    0.845148,
    0.704534,
    0.414568,
    0.0,
]

MIN_STEPS, MAX_STEPS = 1, 80
MIN_CFG, MAX_CFG = 0.0, 20.0
MIN_DENOISE, MAX_DENOISE = 0.05, 1.0


def build_turbo_sigmas(steps: int) -> list[float]:
    """Resample the calibrated Turbo sigma curve to `steps` sampling steps."""
    steps = max(MIN_STEPS, min(50, int(steps)))
    n = len(TURBO_ANCHORS) - 1
    if steps == n:
        return list(TURBO_ANCHORS)
    out: list[float] = []
    for i in range(steps):
        pos = i * n / steps
        j = min(int(math.floor(pos)), n - 1)
        frac = pos - j
        val = TURBO_ANCHORS[j] + (TURBO_ANCHORS[j + 1] - TURBO_ANCHORS[j]) * frac
        out.append(round(val, 6))
    out.append(0.0)
    return out


def apply_denoise_sigmas(sigmas: list[float], denoise: float) -> list[float]:
    """Keep only the tail of a sigma schedule based on denoise strength."""
    denoise = max(MIN_DENOISE, min(MAX_DENOISE, float(denoise)))
    total = len(sigmas) - 1
    kept = max(1, min(total, round(total * denoise)))
    return sigmas[-(kept + 1) :]


def sigmas_to_str(sigmas: list[float]) -> str:
    """Format a sigma list for ComfyUI ManualSigmas."""
    return ", ".join(
        f"{s:.6f}".rstrip("0").rstrip(".") if s not in (0.0, 1.0) else f"{s:g}"
        for s in sigmas
    )


def make_magenta_guide(orig_rgb: Image.Image, mask_l: Image.Image) -> Image.Image:
    """Overlay a bright magenta highlight onto masked pixels for visual guide models."""
    base = orig_rgb.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (255, 0, 220, 0))
    mask_arr = np.array(mask_l, dtype=np.uint8)
    overlay_alpha = np.where(mask_arr > 10, 125, 0).astype(np.uint8)
    overlay.putalpha(Image.fromarray(overlay_alpha, mode="L"))
    return Image.alpha_composite(base, overlay).convert("RGB")


def make_bw_mask_rgb(mask_l: Image.Image) -> Image.Image:
    """Convert an L mask into a pure white-on-black RGB PNG for ComfyUI ImageToMask."""
    arr = np.array(mask_l.convert("L"), dtype=np.uint8)
    bw = np.where(arr > 10, 255, 0).astype(np.uint8)
    return Image.fromarray(bw, mode="L").convert("RGB")


def build_standard_graph(
    *,
    ckpt_name: str,
    prompt: str,
    negative_prompt: str = "",
    seed: int = 0,
    width: int = 1024,
    height: int = 1024,
    steps: int = 20,
    cfg: float = 7.0,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    denoise: float = 1.0,
    orig_server_name: str | None = None,
    mask_server_name: str | None = None,
) -> dict[str, Any]:
    """Build a standard ComfyUI CheckpointLoaderSimple + KSampler workflow graph.

    Node IDs "11" (sampler), "12" (VAEDecode), and "13" (SaveImage) stay aligned
    across engines so WebSocket progress reporting works uniformly.
    """
    graph: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt_name},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["1", 1], "text": prompt},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["1", 1], "text": negative_prompt},
        },
    }

    if orig_server_name and mask_server_name:
        graph["20"] = {
            "class_type": "LoadImage",
            "inputs": {"image": orig_server_name},
        }
        graph["21"] = {
            "class_type": "LoadImage",
            "inputs": {"image": mask_server_name},
        }
        graph["24"] = {
            "class_type": "ImageToMask",
            "inputs": {"image": ["21", 0], "channel": "red"},
        }
        graph["22"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["20", 0], "vae": ["1", 2]},
        }
        graph["23"] = {
            "class_type": "SetLatentNoiseMask",
            "inputs": {"samples": ["22", 0], "mask": ["24", 0]},
        }
        latent_ref = ["23", 0]
    elif orig_server_name:
        graph["20"] = {
            "class_type": "LoadImage",
            "inputs": {"image": orig_server_name},
        }
        graph["22"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["20", 0], "vae": ["1", 2]},
        }
        latent_ref = ["22", 0]
    else:
        graph["4"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": int(width),
                "height": int(height),
                "batch_size": 1,
            },
        }
        latent_ref = ["4", 0]

    graph["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": latent_ref,
            "seed": int(seed),
            "steps": max(MIN_STEPS, min(MAX_STEPS, int(steps))),
            "cfg": round(max(MIN_CFG, min(MAX_CFG, float(cfg))), 2),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": round(max(MIN_DENOISE, min(MAX_DENOISE, float(denoise))), 2),
        },
    }
    graph["12"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["11", 0], "vae": ["1", 2]},
    }
    graph["13"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["12", 0], "filename_prefix": "HyperStudio"},
    }
    return graph


def build_qwen21_graph(
    *,
    prompt: str,
    negative_prompt: str = "",
    seed: int = 0,
    width: int = 1024,
    height: int = 1024,
    unet_name: str = DEFAULT_QWEN_UNET,
    clip_name: str = DEFAULT_QWEN_CLIP,
    vae_name: str = DEFAULT_QWEN_VAE,
    orig_server_name: str | None = None,
    guide_server_name: str | None = None,
    edit_resolution: int = 1024,
    sigmas: list[float] | None = None,
    cfg: float = 1.0,
) -> dict[str, Any]:
    """Build a Qwen Image 2.1 Turbo workflow graph for ComfyUI."""
    if sigmas is None:
        sigmas = list(TURBO_ANCHORS)

    encode_inputs: dict[str, Any] = {
        "clip": ["3", 0],
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "resolution": int(edit_resolution if orig_server_name else 1024),
    }

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "QwenImage21Cache",
            "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": clip_name,
                "type": "qwen_image",
                "device": "default",
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "7": {
            "class_type": "ManualSigmas",
            "inputs": {"sigmas": sigmas_to_str(sigmas)},
        },
        "8": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler"},
        },
        "9": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": int(seed)},
        },
        "10": {
            "class_type": "CFGGuider",
            "inputs": {
                "model": ["2", 0],
                "positive": ["5", 0],
                "negative": ["5", 1],
                "cfg": round(max(MIN_CFG, min(MAX_CFG, float(cfg))), 2),
            },
        },
        "12": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["11", 0], "vae": ["4", 0]},
        },
        "13": {
            "class_type": "SaveImage",
            "inputs": {"images": ["12", 0], "filename_prefix": "HyperStudio"},
        },
    }

    if orig_server_name:
        encode_inputs["vae"] = ["4", 0]
        graph["20"] = {
            "class_type": "LoadImage",
            "inputs": {"image": orig_server_name},
        }
        encode_inputs["images.image_1"] = ["20", 0]
        if guide_server_name:
            graph["21"] = {
                "class_type": "LoadImage",
                "inputs": {"image": guide_server_name},
            }
            encode_inputs["images.image_2"] = ["21", 0]
        latent_ref = ["5", 2]
    else:
        graph["6"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": int(width),
                "height": int(height),
                "batch_size": 1,
            },
        }
        latent_ref = ["6", 0]

    graph["5"] = {
        "class_type": "TextEncodeQwenImage21",
        "inputs": encode_inputs,
    }
    graph["11"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["9", 0],
            "guider": ["10", 0],
            "sampler": ["8", 0],
            "sigmas": ["7", 0],
            "latent_image": latent_ref,
        },
    }
    return graph
