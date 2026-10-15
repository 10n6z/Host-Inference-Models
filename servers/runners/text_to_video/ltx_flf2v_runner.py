import os
import torch
from diffusers import LTXConditionPipeline
from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
from diffusers.utils import export_to_video
from runners.gpu_utils import has_multiple_cuda_devices, maybe_enable_multi_gpu


class LTXFLF2VRunner:
    """First-last-frame video via LTX-Video conditioning.

    Wan2.1-FLF2V-14B is the only dedicated FLF2V model published, and at
    ~80s/step on 720p it cannot finish inside this host's 1800s ceiling. LTX
    reaches the same capability by conditioning on frames at explicit indices:
    pin the supplied image at frame 0 and the final image at the last frame,
    and the model interpolates between them.
    """

    def __init__(self):
        self.model_path = os.getenv(
            "LTX_FLF2V_MODEL_PATH", "/gpt-lab/long/models/text-to-video/ltx-distilled"
        )
        self.pipe = None

    def load_model(self):
        if self.pipe is not None:
            return self.pipe
        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(f"LTX FLF2V model folder not found: {self.model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. LTX FLF2V needs GPU inference.")
        self.pipe = LTXConditionPipeline.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            **({"device_map": "balanced"} if has_multiple_cuda_devices() else {}),
        )
        maybe_enable_multi_gpu(self.pipe)
        return self.pipe

    def generate(
        self,
        prompt: str,
        image,
        output_path: str,
        last_image=None,
        negative_prompt: str | None = None,
        width: int = 768,
        height: int = 512,
        num_frames: int = 97,
        steps: int = 8,
        guidance_scale: float = 1.0,
        seed: int | None = None,
        fps: int = 24,
        decode_timestep: float = 0.03,
        decode_noise_scale: float = 0.025,
        strength: float = 1.0,
    ) -> str:
        if last_image is None:
            raise ValueError("LTX FLF2V needs both a first and a last frame.")
        pipe = self.load_model()
        generator = torch.Generator("cpu").manual_seed(int(seed)) if seed is not None else None

        # LTX packs frames in groups of 8 (+1), so the final conditionable index
        # is the last whole group rather than num_frames - 1.
        frames = int(num_frames)
        last_index = max(0, ((frames - 1) // 8) * 8)
        conditions = [
            LTXVideoCondition(image=image, frame_index=0, strength=float(strength)),
            LTXVideoCondition(image=last_image, frame_index=last_index, strength=float(strength)),
        ]

        result = pipe(
            conditions=conditions,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=int(width),
            height=int(height),
            num_frames=frames,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
            decode_timestep=float(decode_timestep),
            decode_noise_scale=float(decode_noise_scale),
        )
        export_to_video(result.frames[0], output_path, fps=int(fps))
        return output_path
