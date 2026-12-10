from datetime import datetime
from pathlib import Path
import random
import threading
import time

from diffusers import AutoencoderTiny, DiffusionPipeline
import gradio as gr
import torch

MODEL_ID = "SimianLuo/LCM_Dreamshaper_v7"
FAST_DECODER_ID = "madebyollin/taesd"
USE_FAST_DECODER = True  # False = original decoder: slightly finer detail, much slower
OUTPUT_DIR = Path("outputs")

_pipeline: DiffusionPipeline | None = None
_pipeline_lock = threading.Lock()

CUSTOM_CSS = """
.gradio-container {
    max-width: 820px !important;
    margin: 0 auto !important;
    padding: 32px 18px !important;
}
.app-header, .status-box { text-align: center; }
.app-header h1 {
    margin: 0 0 6px;
    font-size: 40px;
    font-weight: 700;
    color: #FFB627;
}
.app-header p { margin: 0; color: #C9B8EC; }
.output-image img { object-fit: contain; }
.actions { justify-content: center; }
button.primary, button.secondary { border-radius: 999px !important; min-height: 48px; }
@media (max-width: 600px) { .app-header h1 { font-size: 30px; } }
"""


def build_theme() -> gr.themes.Base:
    """Plum and marigold theme, identical in light and dark browser modes."""
    colors = {
        "body_background_fill": "#1C1230",
        "background_fill_primary": "#2A1D45",
        "background_fill_secondary": "#231739",
        "block_background_fill": "#2A1D45",
        "block_border_color": "#463368",
        "border_color_primary": "#463368",
        "body_text_color": "#F4EEFF",
        "body_text_color_subdued": "#C9B8EC",
        "block_label_text_color": "#F4EEFF",
        "block_label_background_fill": "#2A1D45",
        "block_title_text_color": "#F4EEFF",
        "block_info_text_color": "#C9B8EC",
        "input_background_fill": "#1C1230",
        "input_border_color": "#5A4482",
        "input_border_color_focus": "#FFB627",
        "input_placeholder_color": "#9C89C4",
        "button_primary_background_fill": "#FFB627",
        "button_primary_background_fill_hover": "#FFC654",
        "button_primary_text_color": "#1C1230",
        "button_secondary_background_fill": "#3A2A5C",
        "button_secondary_background_fill_hover": "#463368",
        "button_secondary_text_color": "#F4EEFF",
        "slider_color": "#FFB627",
        "checkbox_background_color_selected": "#FFB627",
        "checkbox_border_color_selected": "#FFB627",
        "color_accent": "#FFB627",
        "color_accent_soft": "#3A2A5C",
        "table_even_background_fill": "#2A1D45",
        "table_odd_background_fill": "#231739",
    }
    theme = gr.themes.Base(
        font=[gr.themes.GoogleFont("Sora"), "Segoe UI", "sans-serif"],
    )
    dark = {f"{k}_dark": v for k, v in colors.items() if k != "color_accent"}
    theme.set(**colors, **dark)
    return theme


EXAMPLE_PROMPTS = [
    [
        "A serene alpine lake at sunrise, mist rising over pine trees, golden hour light, photorealistic, 35mm photography",
    ],
    [
        "Cozy isometric cyberpunk ramen shop on a rainy night, neon reflections on wet pavement, ultra detailed",
    ],
    [
        "Minimalist studio portrait of an astronaut holding a glowing terrarium, soft rim lighting, editorial style",
    ],
]


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select the best available torch device and floating-point dtype."""
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def get_pipeline() -> DiffusionPipeline:
    """Lazily load and cache the Stable Diffusion pipeline."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    with _pipeline_lock:
        if _pipeline is None:
            device, dtype = get_device_and_dtype()
            pipe = DiffusionPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=dtype,
            ).to(device)
            # Attention slicing saves GPU memory but slows generation, so
            # only use it on the memory-constrained Apple GPU path.
            if device == "mps":
                pipe.enable_attention_slicing()
            if USE_FAST_DECODER:
                try:
                    pipe.vae = AutoencoderTiny.from_pretrained(
                        FAST_DECODER_ID, torch_dtype=dtype
                    ).to(device)
                except OSError as error:
                    print(f"Fast decoder unavailable, using the original: {error}")
            _pipeline = pipe

    return _pipeline


def resolve_seed(seed: int | float | None) -> int:
    """Return a concrete non-negative seed, picking randomly when seed < 0."""
    if seed is None or int(seed) < 0:
        return random.randint(0, 2**32 - 1)
    return int(seed)


def generate_image(
    prompt: str,
    steps: int,
    guidance_scale: float,
    width: int,
    height: int,
    seed: int | float,
    save_output: bool,
    progress: gr.Progress = gr.Progress(),
):
    """Generate an image from a text prompt using LCM Dreamshaper v7."""
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise gr.Error("Please enter a prompt before generating an image.")

    device, _ = get_device_and_dtype()
    active_seed = resolve_seed(seed)

    progress(0.0, desc="Loading Stable Diffusion pipeline...")
    pipe = get_pipeline()

    generator = torch.Generator(device="cpu").manual_seed(active_seed)
    total_steps = max(int(steps), 1)

    def on_step_end(_pipe, step_index: int, _timestep, callback_kwargs: dict):
        fraction = (step_index + 1) / total_steps
        progress(fraction, desc=f"Denoising step {step_index + 1}/{total_steps}...")
        return callback_kwargs

    start_time = time.perf_counter()
    result = pipe(
        prompt=cleaned_prompt,
        num_inference_steps=total_steps,
        guidance_scale=float(guidance_scale),
        width=int(width),
        height=int(height),
        generator=generator,
        callback_on_step_end=on_step_end,
    )
    elapsed = time.perf_counter() - start_time
    image = result.images[0]

    saved_note = "Not saved to disk"
    if save_output:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"generated_{timestamp}_seed_{active_seed}.png"
        image.save(output_path)
        saved_note = str(output_path)

    status = (
        f"**Done in {elapsed:.1f}s** on {device.upper()}  \n"
        f"Seed {active_seed}, size {int(width)}x{int(height)}, "
        f"{total_steps} steps, guidance {float(guidance_scale):.1f}  \n"
        f"Saved: {saved_note}"
    )
    return image, status


def build_ui() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    device, dtype = get_device_and_dtype()
    dtype_label = "float16" if dtype == torch.float16 else "float32"

    with gr.Blocks(title="Imagine Studio") as demo:
        gr.Markdown(
            f"""
            # Imagine Studio
            Turn ideas into images on your own computer, running on {device.upper()} ({dtype_label})
            """,
            elem_classes=["app-header"],
        )

        output_image = gr.Image(
            label="Your image",
            type="pil",
            format="png",
            buttons=["download", "fullscreen"],
            height=512,
            elem_classes=["output-image"],
        )
        status_output = gr.Markdown(
            value="Describe an image below, then click **Create image**.",
            elem_classes=["status-box"],
        )
        prompt = gr.Textbox(
            label="Prompt",
            placeholder="Describe the image you want to generate...",
            lines=2,
            max_lines=6,
            autofocus=True,
        )
        with gr.Row(elem_classes=["actions"]):
            generate_btn = gr.Button("Create image", variant="primary", scale=2)
            reset_btn = gr.Button("Reset", variant="secondary", scale=1)

        with gr.Accordion("Image settings", open=False):
            with gr.Row():
                steps = gr.Slider(1, 12, value=4, step=1, label="Steps",
                                  info="4 is fast. 6 to 8 adds a little detail.")
                guidance_scale = gr.Slider(1.0, 15.0, value=7.5, step=0.5,
                                           label="Guidance scale")
            with gr.Row():
                width = gr.Slider(256, 768, value=512, step=64, label="Width",
                                  info="384 is quicker than 512.")
                height = gr.Slider(256, 768, value=512, step=64, label="Height")
            with gr.Row():
                seed = gr.Number(value=-1, precision=0, label="Seed",
                                 info="Use -1 for a random seed.")
                save_output = gr.Checkbox(value=True, label="Save image to outputs/")

        with gr.Accordion("Starter prompts", open=False):
            gr.Examples(examples=EXAMPLE_PROMPTS, inputs=[prompt], label=None)

        settings = [steps, guidance_scale, width, height, seed, save_output]
        reset_btn.click(
            fn=lambda: ["", 4, 7.5, 512, 512, -1, True, None],
            outputs=[prompt, *settings, output_image],
        )
        gr.on(
            triggers=[generate_btn.click, prompt.submit],
            fn=generate_image,
            inputs=[prompt, *settings],
            outputs=[output_image, status_output],
            concurrency_limit=1,  # one shared pipeline: run requests in turn
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    # Load the model while the browser opens, so the first image starts sooner.
    threading.Thread(target=get_pipeline, daemon=True).start()
    app.queue().launch(
        theme=build_theme(),
        css=CUSTOM_CSS,
    )
