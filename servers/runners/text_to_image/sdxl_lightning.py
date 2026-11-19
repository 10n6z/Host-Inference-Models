import math
import os
import torch
from diffusers import EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline, UNet2DConditionModel
from safetensors.torch import load_file


class SDXLLightningRunner:
    def __init__(self):
        self.model_path = os.getenv(
            "SDXL_LIGHTNING_MODEL_PATH",
            "/gpt-lab/long/models/text-to-image/sdxl-lightning",
        )
        self.base_model_path = os.getenv(
            "SDXL_BASE_MODEL_PATH",
            "/gpt-lab/long/models/text-to-image/sdxl-base-1.0",
        )
        self.pipe = None
        self.img2img = None

    def weight_files(self) -> list[str]:
        """What load() reads, for the memory budget: the folder holds every step
        count and full checkpoints too (46GiB), but only the 4-step UNet and the
        base model's fp16 encoders and VAE go on the GPU (~6.5GiB)."""
        return [
            os.path.join(self.model_path, "sdxl_lightning_4step_unet.safetensors"),
            os.path.join(self.base_model_path, "text_encoder", "model.fp16.safetensors"),
            os.path.join(self.base_model_path, "text_encoder_2", "model.fp16.safetensors"),
            os.path.join(self.base_model_path, "vae", "diffusion_pytorch_model.fp16.safetensors"),
        ]

    def load(self):
        if self.pipe is not None:
            return self.pipe

        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(f"SDXL-Lightning model folder not found: {self.model_path}")
        if not os.path.isdir(self.base_model_path):
            raise FileNotFoundError(f"SDXL base model folder not found: {self.base_model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. SDXL-Lightning needs GPU inference.")

        ckpt_path = os.path.join(self.model_path, "sdxl_lightning_4step_unet.safetensors")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"SDXL-Lightning 4-step UNet checkpoint not found: {ckpt_path}")

        unet = UNet2DConditionModel.from_config(self.base_model_path, subfolder="unet").to("cuda", torch.float16)
        unet.load_state_dict(load_file(ckpt_path, device="cuda"))
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            self.base_model_path,
            unet=unet,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            local_files_only=True,
        ).to("cuda")
        self.pipe.scheduler = EulerDiscreteScheduler.from_config(
            self.pipe.scheduler.config,
            timestep_spacing="trailing",
        )
        self.pipe.vae.enable_tiling()
        return self.pipe

    def generate(
        self,
        prompt: str,
        output_path: str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 4,
        guidance_scale: float = 0.0,
        seed: int | None = None,
        num_images: int = 1,
        image=None,
        strength: float = 0.6,
    ) -> str:
        pipe = self.load()

        generator = None
        if seed is not None:
            generator = torch.Generator("cpu").manual_seed(int(seed))

        if image is not None:
            # Img2img reuses the loaded components (from_pipe): no second copy in VRAM.
            if self.img2img is None:
                self.img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
            result = self.img2img(
                prompt=prompt,
                image=image.resize((int(width), int(height))),
                strength=float(strength),
                # Diffusers runs int(steps * strength) denoising steps; zero crashes with a tensor reshape error.
                num_inference_steps=max(steps, math.ceil(1 / float(strength))),
                guidance_scale=guidance_scale,
                generator=generator,
                num_images_per_prompt=int(num_images),
            ).images[0]
            result.save(output_path)
            return output_path

        image = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            num_images_per_prompt=int(num_images),
        ).images[0]

        image.save(output_path)
        return output_path
