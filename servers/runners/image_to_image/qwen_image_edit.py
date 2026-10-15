import os
import torch
from diffusers import QwenImageEditPlusPipeline


class QwenImageEditRunner:
    """Qwen-Image-Edit-2509 image editing runner (QwenImageEditPlusPipeline).

    Takes one or more input images plus an edit instruction and returns the
    edited image. Available in diffusers >= 0.36 (shared `host-models` env).
    """

    def __init__(self):
        self.model_path = os.getenv(
            "QWEN_IMAGE_EDIT_MODEL_PATH",
            "/gpt-lab/long/models/text-to-image/qwen-image-edit-2509",
        )
        self.pipe = None

    def load(self):
        if self.pipe is not None:
            return self.pipe

        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(f"Qwen-Image-Edit model folder not found: {self.model_path}")

        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        # A 20B edit model on a GPU shared with flux2_server and magi_server
        # OOMs even with tiling, so keep only the active submodule resident.
        if hasattr(self.pipe, "enable_sequential_cpu_offload"):
            self.pipe.enable_sequential_cpu_offload(gpu_id=0)
        else:
            self.pipe.enable_model_cpu_offload(gpu_id=0)
        # Tiling additionally caps peak decode memory.
        for method in ("enable_vae_tiling", "enable_vae_slicing", "enable_attention_slicing"):
            fn = getattr(self.pipe, method, None)
            if fn is not None:
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001
                    print(f"{method} unavailable on QwenImageEditPlusPipeline: {exc}")
        self.pipe.set_progress_bar_config(disable=True)

        return self.pipe

    def generate(
        self,
        prompt: str,
        images: list,
        output_path: str,
        negative_prompt: str = " ",
        steps: int = 40,
        true_cfg_scale: float = 4.0,
        guidance_scale: float = 1.0,
        seed: int | None = None,
        num_images: int = 1,
    ) -> str:
        pipe = self.load()

        # Always build an explicit CPU generator (never pass None) -- with
        # enable_model_cpu_offload(), passing generator=None can still hit a
        # diffusers code path that mixes cuda:0/cpu tensors internally for
        # this pipeline family (confirmed on flux2_klein, same pattern).
        effective_seed = int(seed) if seed is not None else int.from_bytes(os.urandom(4), "big")
        generator = torch.Generator(device="cpu").manual_seed(effective_seed)

        with torch.inference_mode():
            image = pipe(
                image=images,
                prompt=prompt,
                negative_prompt=negative_prompt or " ",
                num_inference_steps=int(steps),
                true_cfg_scale=float(true_cfg_scale),
                guidance_scale=float(guidance_scale),
                generator=generator,
                num_images_per_prompt=int(num_images),
            ).images[0]

        image.save(output_path)
        return output_path
