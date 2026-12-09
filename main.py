from datetime import datetime
from pathlib import Path
import random
import threading
import time

from diffusers import StableDiffusionPipeline
import gradio as gr
import torch

MODEL_ID = "runwayml/stable-diffusion-v1-5"
OUTPUT_DIR = Path("outputs")

_pipeline: StableDiffusionPipeline | None = None
_pipeline_lock = threading.Lock()

CUSTOM_CSS = """
.app-header {
    margin-bottom: 0.5rem;
}
.status-box {
    padding: 0.75rem 1rem;
    border-radius: 0.5rem;
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
}
"""

EXAMPLE_PROMPTS = [
    [
        "A serene alpine lake at sunrise, mist rising over pine trees, golden hour light, photorealistic, 35mm photography",
        "blurry, oversaturated, watermark, low quality",
    ],
    [
        "Cozy isometric cyberpunk ramen shop on a rainy night, neon reflections on wet pavement, ultra detailed",
        "blurry, distorted, deformed, text, watermark",
    ],
    [
        "Minimalist studio portrait of an astronaut holding a glowing terrarium, soft rim lighting, editorial style",
        "low resolution, extra limbs, grainy, artifacts",
    ],
]


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select the best available torch device and floating-point dtype."""
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def get_pipeline() -> StableDiffusionPipeline:
    """Lazily load and cache the Stable Diffusion pipeline."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    with _pipeline_lock:
        if _pipeline is None:
            device, dtype = get_device_and_dtype()
            pipe = StableDiffusionPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=dtype,
            ).to(device)
            # Reduce peak memory usage on Macs with 8GB-16GB unified RAM.
            pipe.enable_attention_slicing()
            _pipeline = pipe

    return _pipeline


def resolve_seed(seed: int | float | None) -> int:
    """Return a concrete non-negative seed, picking randomly when seed < 0."""
    if seed is None or int(seed) < 0:
        return random.randint(0, 2**32 - 1)
    return int(seed)


def generate_image(
    prompt: str,
    negative_prompt: str,
    steps: int,
    guidance_scale: float,
    width: int,
    height: int,
    seed: int | float,
    save_output: bool,
    progress: gr.Progress = gr.Progress(),
):
    """Generate an image from a text prompt using Stable Diffusion v1.5."""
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
        negative_prompt=(negative_prompt or "").strip() or None,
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
        saved_note = f"`{output_path}`"

    status = (
        f"**Done** in `{elapsed:.1f}s` on `{device.upper()}`  \n"
        f"- **Seed:** `{active_seed}` | **Size:** `{int(width)}x{int(height)}` | "
        f"**Steps:** `{total_steps}` | **CFG:** `{float(guidance_scale):.1f}`  \n"
        f"- **Saved:** {saved_note}"
    )
    return image, status


def build_ui() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    device, dtype = get_device_and_dtype()
    dtype_label = "float16" if dtype == torch.float16 else "float32"

    with gr.Blocks(title="Stable Diffusion Image Generator") as demo:
        gr.Markdown(
            f"""
            # Stable Diffusion Image Generator
            Generate images locally with `{MODEL_ID}` running on **`{device.upper()}`** (`{dtype_label}`).
            """,
            elem_classes=["app-header"],
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to generate...",
                    lines=3,
                    max_lines=6,
                    autofocus=True,
                )
                negative_prompt = gr.Textbox(
                    label="Negative Prompt (Optional)",
                    placeholder="Elements to avoid, e.g. blurry, low quality, distorted, watermark",
                    lines=2,
                    max_lines=4,
                )

                with gr.Accordion("Generation Settings", open=False):
                    with gr.Row():
                        steps = gr.Slider(
                            minimum=1,
                            maximum=50,
                            value=25,
                            step=1,
                            label="Inference Steps",
                        )
                        guidance_scale = gr.Slider(
                            minimum=1.0,
                            maximum=15.0,
                            value=7.5,
                            step=0.5,
                            label="Guidance Scale (CFG)",
                        )
                    with gr.Row():
                        width = gr.Slider(
                            minimum=256,
                            maximum=768,
                            value=512,
                            step=64,
                            label="Width",
                        )
                        height = gr.Slider(
                            minimum=256,
                            maximum=768,
                            value=512,
                            step=64,
                            label="Height",
                        )
                    with gr.Row():
                        seed = gr.Number(
                            value=-1,
                            precision=0,
                            label="Seed",
                            info="Use -1 for a random seed.",
                        )
                        save_output = gr.Checkbox(
                            value=True,
                            label="Save image to outputs/",
                        )

                with gr.Row():
                    generate_btn = gr.Button("Generate Image", variant="primary", scale=2)
                    clear_btn = gr.ClearButton(
                        components=[prompt, negative_prompt],
                        value="Clear Prompts",
                        scale=1,
                    )

                gr.Examples(
                    examples=EXAMPLE_PROMPTS,
                    inputs=[prompt, negative_prompt],
                    label="Starter Prompts",
                )

            with gr.Column(scale=6):
                output_image = gr.Image(
                    label="Generated Image",
                    type="pil",
                    format="png",
                    buttons=["download", "fullscreen"],
                    height=540,
                )
                status_output = gr.Markdown(
                    value="Ready. Enter a prompt and click **Generate Image**.",
                    elem_classes=["status-box"],
                )

        generation_inputs = [
            prompt,
            negative_prompt,
            steps,
            guidance_scale,
            width,
            height,
            seed,
            save_output,
        ]
        generation_outputs = [output_image, status_output]

        generate_btn.click(
            fn=generate_image,
            inputs=generation_inputs,
            outputs=generation_outputs,
        )
        prompt.submit(
            fn=generate_image,
            inputs=generation_inputs,
            outputs=generation_outputs,
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.queue().launch(
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )
