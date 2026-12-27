<div align="center">

<img src="assets/banner.png" alt="Hyper Studio" width="100%" />

<br />

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab.svg)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](hyper_studio/server.py)
[![ComfyUI](https://img.shields.io/badge/Engine-ComfyUI-4cc2ff.svg)](https://github.com/comfyanonymous/ComfyUI)
[![Themes](https://img.shields.io/badge/Themes-Fluid%20Glass%20%7C%20Dark%20%7C%20Light-818cf8.svg)](#interface-showcase)

**A clean, lightweight Fluid Glass web studio frontend for [ComfyUI](https://github.com/comfyanonymous/ComfyUI).**  
Zero build step. Pure Python (FastAPI + aiohttp) backend and vanilla HTML/CSS/JS frontend.

</div>

---

## Interface Showcase

<div align="center">
  <img src="assets/screenshot-fluid-glass.png" alt="Hyper Studio — Fluid Glass Theme" width="100%" />
  <br />
  <sub><b>Fluid Glass</b> — Default optical liquid-glass darkroom workspace</sub>
</div>

<br />

<table>
  <tr>
    <td align="center" width="25%">
      <img src="assets/screenshot-edit-mask.png" alt="Hyper Studio — Edit and Mask Canvas" width="100%" /><br />
      <sub><b>Edit &amp; Mask Canvas</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshot-dark.png" alt="Hyper Studio — Dark Theme" width="100%" /><br />
      <sub><b>Dark Theme</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshot-light.png" alt="Hyper Studio — Light Theme" width="100%" /><br />
      <sub><b>Light Theme</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshot-mobile.png" alt="Hyper Studio — Mobile Layout" width="52%" /><br />
      <sub><b>Mobile &amp; Tablet UX</b></sub>
    </td>
  </tr>
</table>

---

## Features

- **Real-time WebSocket progress** — Live percentage bar, `Step X/Y`, stage labels, elapsed time, and ETA straight from ComfyUI's WebSocket stream.
- **Survives browser refreshes** — Server-side job tracking and `localStorage` preferences mean F5 reloads and theme switches never interrupt a run or clear your prompt.
- **Dual ComfyUI engines** — Dynamic model discovery via `/api/object_info`:
  - **Standard Checkpoint** (`CheckpointLoaderSimple` + `KSampler`): works out of the box with SDXL, SD 1.5, and standard ComfyUI checkpoints for Text-to-Image, Image-to-Image, and Latent Mask Inpainting.
  - **Qwen 2.1 Turbo** (`UNETLoader` + `TextEncodeQwenImage21` + `ManualSigmas`): supports resampled Turbo schedules, negative prompts, and magenta-guided mask editing with optional Strict Mask Lock feathering.
- **Built-in Canvas Mask Editor** — Spacious stage-sized HTML5 Canvas with drag & drop, `Ctrl+V` paste, brush/eraser, size preview ring, 25-step Undo (`Ctrl+Z`), Strict Mask Lock, and Gaussian feathering.
- **Persistent gallery** — Horizontal filmstrip with lightbox preview, generation metadata, one-click send to Edit & Mask, download, and delete.
- **Live backend configuration** — Point Hyper Studio at any local or remote ComfyUI instance (including SSH tunnels) from the in-app **Settings** modal or `COMFY_URL`.
- **Mobile & tablet ready** — Dedicated 3-tab touch layout (`Prompt` / `Mask` / `Stage`) below `820px` with sticky bottom CTA, touch-friendly targets, `16px` inputs (no mobile zoom), auto-switch to finished image on completion, and responsive tablet landscape split view.
- **Fluid Glass, Dark & Light studio themes** — Optical liquid-glass default with translucent panes and specular rims, plus neutral darkroom and daylight paper toggles (with `prefers-reduced-transparency` and `prefers-reduced-motion` support).

---

## Quick Start

### With `pip`

```bash
git clone https://github.com/iijawadm/hyper-studio.git
cd hyper-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m hyper_studio
```

### With `uv`

```bash
git clone https://github.com/iijawadm/hyper-studio.git
cd hyper-studio
uv run --with-requirements requirements.txt python -m hyper_studio
```

Open **http://127.0.0.1:7860** in your browser.

---

## Connecting to ComfyUI

By default, Hyper Studio connects to `http://127.0.0.1:8188`. You can change the backend URL in three ways:

1. **In the UI**: Click the connection status pill or **Settings** icon in the top bar, enter your ComfyUI URL, test it, and save.
2. **CLI flag**:
   ```bash
   python -m hyper_studio --comfy-url http://192.168.1.50:8188 --host 127.0.0.1 --port 7860
   ```
3. **Environment variables**:
   - `COMFY_URL` — ComfyUI server URL (default `http://127.0.0.1:8188`)
   - `STUDIO_HOST` — Bind address (default `127.0.0.1`)
   - `STUDIO_PORT` — Web UI port (default `7860`)
   - `HYPER_OUTPUT_DIR` — Where saved images and `history.json` are stored (default `./outputs`)
   - `HYPER_QWEN_UNET` / `HYPER_QWEN_CLIP` / `HYPER_QWEN_VAE` — Default filenames for the Qwen 2.1 Turbo engine

---

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+Enter` / `Cmd+Enter` | Generate image or apply edit |
| `Ctrl+V` | Paste an image directly into Edit & Mask |
| `B` | Switch to Brush tool |
| `E` | Switch to Eraser tool |
| `[` / `]` | Decrease / increase brush size |
| `Ctrl+Z` / `Cmd+Z` | Undo last mask stroke |
| `Esc` | Close modal or image lightbox |

---

## Architecture

```text
hyper-studio/
├── assets/
│   ├── banner.png                  # Hero banner
│   ├── screenshot-fluid-glass.png  # Fluid Glass theme preview
│   ├── screenshot-edit-mask.png    # Canvas Mask Editor preview
│   ├── screenshot-dark.png         # Dark theme preview
│   └── screenshot-light.png        # Light theme preview
├── hyper_studio/
│   ├── __init__.py                 # Package version
│   ├── __main__.py                 # python -m hyper_studio entrypoint
│   ├── workflows.py                # ComfyUI graph builders (Standard & Qwen 2.1 Turbo)
│   ├── comfy_client.py             # Async ComfyUI REST/WebSocket helpers & model discovery
│   └── server.py                   # FastAPI server, job runner, gallery & WebSocket hub
├── static/
│   ├── index.html                  # Studio layout shell
│   ├── styles.css                  # Fluid Glass / Dark / Light design tokens & layout
│   └── app.js                      # Canvas mask editor, live WS progress & state persistence
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## License

Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).
