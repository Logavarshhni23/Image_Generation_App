# Stable Diffusion Image Generator

A local text-to-image web application built with **Gradio** and **Hugging Face Diffusers** (`runwayml/stable-diffusion-v1-5`). It automatically selects Apple Silicon GPU acceleration (`MPS`) when available, falls back to `CUDA` or `CPU`, and provides interactive generation controls in your browser.

## Features

- **Gradio Web UI** with prompt and optional negative prompt inputs, starter prompt examples, and live denoising progress updates.
- **Hardware Auto-Detection**: Uses `mps` (`float16`) on Apple Silicon Macs, `cuda` (`float16`) on NVIDIA GPUs, or `cpu` (`float32`), with attention slicing enabled to reduce peak memory usage.
- **Lazy Model Loading**: Starts the web server immediately and loads/caches the Stable Diffusion pipeline on the first generation request.
- **Configurable Generation Settings**:
  - Inference Steps (`1`–`50`, default `25`)
  - Guidance Scale / CFG (`1.0`–`15.0`, default `7.5`)
  - Image Width & Height (`256`–`768`, step `64`, default `512x512`)
  - Seed (`-1` for random, or any fixed non-negative integer for reproducible outputs)
  - Optional automatic saving to `outputs/generated_<timestamp>_seed_<seed>.png`
- **Built-in Image Actions**: Download or view generated images in fullscreen directly from the UI.

## Prerequisites

- Python **3.13+** (configured in `.python-version` and `pyproject.toml`)
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

## Installation

### Using `uv` (recommended)

```bash
uv sync
```

### Using `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** On the first image generation, `diffusers` will download the `runwayml/stable-diffusion-v1-5` weights from Hugging Face (several gigabytes) and cache them locally.

## Usage

Start the Gradio application:

```bash
uv run main.py
```

Or, with an activated virtual environment:

```bash
python main.py
```

Open the local URL printed in the terminal (typically `http://127.0.0.1:7860/`), enter a prompt, optionally adjust settings under **Generation Settings**, and click **Generate Image**.

## Project Structure

```text
.
├── main.py            # Gradio UI and Stable Diffusion inference pipeline
├── pyproject.toml     # Project metadata and dependencies
├── requirements.txt   # Pip-compatible dependency list
├── uv.lock            # Locked dependency versions for uv
├── outputs/           # Saved PNG images (created automatically when saving is enabled)
└── README.md
```
