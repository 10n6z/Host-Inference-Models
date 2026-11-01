import os

import torch


class LTX25Runner:
    """LTX-2.5 distilled video with native audio (Lightricks/LTX-2.5-Diffusers):
    text-to-video, image-to-video (first frame) and first-last-frame, all from
    one LTX2ConditionPipeline so the three share a single copy of the weights.

    Needs diffusers from main (LTX2Pipeline is not in a release yet) and PyAV
    for muxing the audio track.
    """

    def __init__(self):
        self.model_path = os.getenv("LTX25_MODEL_PATH", "/models/text-to-video/ltx-2.5")
        self.pipe = None

    def load_model(self):
        if self.pipe is not None:
            return self.pipe
        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(f"LTX-2.5 model folder not found: {self.model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. LTX-2.5 needs GPU inference.")

        from diffusers import LTX2ConditionPipeline

        self.pipe = LTX2ConditionPipeline.from_pretrained(self.model_path, dtype=torch.bfloat16, local_files_only=True)
        # The 22B DiT (~38 GB) and the Gemma text encoder (~24 GB) don't fit a
        # 71 GB MIG slice together; offload swaps them in turn.
        self.pipe.enable_model_cpu_offload()
        self.pipe.vae.enable_tiling()
        return self.pipe

    def generate(
        self,
        prompt: str,
        output_path: str,
        negative_prompt: str | None = None,
        width: int = 960,
        height: int = 544,
        num_frames: int = 121,
        seed: int | None = None,
        fps: int = 24,
        image=None,
        last_image=None,
    ) -> str:
        from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
        from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES
        from diffusers.utils import encode_video

        conditions = []
        if image is not None:
            conditions.append(LTX2VideoCondition(frames=image, index=0, strength=1.0))
        if last_image is not None:
            conditions.append(LTX2VideoCondition(frames=last_image, index=-1, strength=1.0))

        pipe = self.load_model()
        generator = torch.Generator("cuda").manual_seed(int(seed)) if seed is not None else None

        # Distilled checkpoint: an explicit sigma schedule and no guidance. The
        # pipeline defaults are the full model's guidance values, and a step
        # count instead of sigmas silently degrades quality (model card).
        video, audio = pipe(
            conditions=conditions or None,
            prompt=prompt,
            negative_prompt=negative_prompt or DEFAULT_NEGATIVE_PROMPT,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            frame_rate=float(fps),
            sigmas=DISTILLED_SIGMA_VALUES,
            guidance_scale=1.0,
            audio_guidance_scale=1.0,
            stg_scale=0.0,
            audio_stg_scale=0.0,
            modality_scale=1.0,
            audio_modality_scale=1.0,
            generator=generator,
            output_type="np",
            return_dict=False,
        )
        encode_video(
            video[0],
            fps=int(fps),
            output_path=output_path,
            audio=audio[0].float().cpu(),
            audio_sample_rate=pipe.vocoder.config.output_sampling_rate,
        )
        return output_path
