import os
import torch
from diffusers import Flux2KleinPipeline


class Flux2KleinRunner:
    """FLUX.2 [klein] 4B text-to-image runner.

    Requires diffusers >= 0.39 (Flux2KleinPipeline), installed in the
    dedicated `host-models-flux2` conda env.
    """

    def __init__(self):
        self.model_path = os.getenv(
            "FLUX2_KLEIN_MODEL_PATH",
            "/gpt-lab/long/models/text-to-image/flux-2-klein-4b",
        )
        self.pipe = None

    def load(self):
        if self.pipe is not None:
            return self.pipe

        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(f"FLUX.2 klein model folder not found: {self.model_path}")

        self.pipe = Flux2KleinPipeline.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        # Klein fits in ~13GB VRAM; offload keeps headroom on the shared GPU.
        self.pipe.enable_model_cpu_offload()

        return self.pipe

    def generate(
        self,
        prompt: str,
        output_path: str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 4,
        guidance_scale: float = 1.0,
        seed: int | None = None,
        num_images: int = 1,
        image=None,
    ) -> str:
        pipe = self.load()

        # enable_model_cpu_offload() keeps the pipeline's nominal device as
        # "cpu" (weights page onto GPU per-submodule only during forward).
        # Passing generator=None hits a diffusers code path for this
        # pipeline that still ends up mixing cuda:0/cpu tensors internally,
        # so always build an explicit CPU generator -- with a random seed
        # when the caller didn't ask for a specific one -- rather than ever
        # passing None.
        effective_seed = int(seed) if seed is not None else int.from_bytes(os.urandom(4), "big")
        generator = torch.Generator(device="cpu").manual_seed(effective_seed)

        try:
            image = pipe(
                # A reference image turns generation into editing.
                image=image,
                prompt=prompt,
                width=int(width),
                height=int(height),
                num_inference_steps=int(steps),
                guidance_scale=float(guidance_scale),
                generator=generator,
                num_images_per_prompt=int(num_images),
            ).images[0]
        except Exception:
            # An OOM part-way through offload leaves submodules stranded across
            # cuda:0 and cpu, and the cached pipeline stays broken for every
            # later request ("Expected all tensors to be on the same device").
            # Drop it so the next call reloads cleanly instead of failing
            # forever until someone restarts the server.
            self.pipe = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            raise

        image.save(output_path)
        return output_path
