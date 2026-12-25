"""Local visual model adapters for the read-only, quality-first comparison."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image, ImageOps

from .qwen_review import GenerationLoopStopper, generated_loop, budgeted_images


@dataclass(frozen=True, slots=True)
class ModelProfile:
    name: str
    checkpoint: str
    precision: str
    family: str
    experimental: bool = False


PROFILES = {
    p.name: p for p in (
        ModelProfile("qwen25-3b", "Qwen/Qwen2.5-VL-3B-Instruct", "bf16", "qwen25"),
        ModelProfile("qwen3-4b", "Qwen/Qwen3-VL-4B-Instruct", "bf16", "qwen3"),
        ModelProfile("qwen3-8b", "Qwen/Qwen3-VL-8B-Instruct", "4bit", "qwen3"),
        ModelProfile("qwen35-9b", "Qwen/Qwen3.5-9B", "4bit", "qwen35"),
        ModelProfile("internvl35-8b", "OpenGVLab/InternVL3_5-8B-HF", "4bit", "internvl"),
        ModelProfile("cosmos2-8b", "nvidia/Cosmos-Reason2-8B", "4bit", "qwen3", True),
    )
}
DEFAULT_MODELS = tuple(PROFILES)


class GatedModelAccessError(RuntimeError):
    pass


def gated_access_hint(profile: ModelProfile, error: Exception) -> dict[str, str] | None:
    if not profile.experimental:
        return None
    if isinstance(error, GatedModelAccessError) or "gated repo" in str(error).lower() or "401 client error" in str(error).lower():
        return {"model_page": f"https://huggingface.co/{profile.checkpoint}",
                "login_command": "hf auth login",
                "instruction": "Request access on the model page and authenticate locally; never put tokens in CLI arguments or reports."}
    return None


def internvl_video_frames(images: list[Any], side: int) -> list[Any]:
    """Fixed square model-native video grid; letterbox instead of distorting."""
    if side<=0 or side%28:
        raise ValueError(f"InternVL video size {side} is not compatible with patch14/pixel-shuffle2")
    return [ImageOps.pad(image,(side,side),method=Image.Resampling.LANCZOS,color=(0,0,0)) for image in images]


class VisualBackend(Protocol):
    def generate(self, images: list[Any], fps: float, mode: str, prompt: str, *, image_token_budget: int = 768) -> tuple[str, dict[str, Any]]: ...
    def close(self) -> None: ...


def input_digest(images: list[Any]) -> str:
    digest = hashlib.sha256()
    for im in images:
        digest.update(str((im.mode,im.size)).encode())
        digest.update(im.tobytes())
    return digest.hexdigest()


def processor_record(inputs: Any) -> dict[str, Any]:
    """Record actual tensors, not just requested resize settings."""
    result = {}
    for key,value in inputs.items():
        if not isinstance(value,torch.Tensor):
            if key=="second_per_grid_ts" and isinstance(value,list):
                result[key]=value
            continue
        if key.startswith("pixel_values"):
            cpu = value.detach().cpu().contiguous()
            result[key] = {"shape":list(cpu.shape),"dtype":str(cpu.dtype),
                           "sha256":hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()}
        elif key in ("image_grid_thw","video_grid_thw","video_sizes","image_sizes","second_per_grid_ts"):
            result[key] = value.detach().cpu().tolist()
    return result


class TransformersBackend:
    """Use native Transformers classes; never execute arbitrary repository code."""

    def __init__(self, profile: ModelProfile) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.profile = profile
        if not torch.cuda.is_available():
            raise RuntimeError("Visual-model comparison profiles require CUDA")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Selected profiles require CUDA BF16 support")
        auth={}
        if profile.experimental:
            from huggingface_hub import get_token
            if not get_token():
                raise GatedModelAccessError("Cosmos requires approved Hugging Face model access and local login")
            auth["token"]=True
        self.processor = AutoProcessor.from_pretrained(profile.checkpoint,trust_remote_code=False,**auth)
        kwargs = dict(device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa",
                      low_cpu_mem_usage=True,trust_remote_code=False,**auth)
        # Match the existing Windows setup: no optional downloaded kernels.
        import transformers
        if int(transformers.__version__.split(".")[0])>=5:
            kwargs["use_kernels"]=False
        if profile.precision=="4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(profile.checkpoint,**kwargs).eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.load_metadata={"device":str(self.device),"precision":profile.precision,
                            "model_class":type(self.model).__name__,"processor_class":type(self.processor).__name__,
                            "commit_hash":getattr(self.model.config,"_commit_hash",None),
                            "attention":"sdpa","transformers":transformers.__version__,
                            "torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
                            "gpu_total_mib":round(torch.cuda.get_device_properties(0).total_memory/2**20,1),
                            "parameter_dtype":str(self.model.dtype),
                            "loaded_4bit":bool(getattr(self.model,"is_loaded_in_4bit",False))}
        if profile.precision=="4bit" and not self.load_metadata["loaded_4bit"]:
            raise RuntimeError("Requested 4-bit mode was not loaded")
        if profile.precision=="bf16" and (self.model.dtype != torch.bfloat16 or
                self.load_metadata["loaded_4bit"] or getattr(self.model, "is_loaded_in_8bit", False) or
                any(p.device.type != "cuda" for p in self.model.parameters())):
            raise RuntimeError("Requested native BF16 mode was not loaded")

    def prepare(self, images: list[Any], fps: float, mode: str, prompt: str, *, image_token_budget: int = 768) -> tuple[Any, dict[str,Any]]:
        if mode not in ("frames","video"):
            raise ValueError(f"Unknown visual input mode: {mode}")
        if mode=="frames":
            content=[]
            for n in range(len(images)):
                content.extend([{"type":"text","text":f"FRAME {n+1}:"},{"type":"image"}])
        else:
            content=[{"type":"video"}]
        content.append({"type":"text","text":prompt})
        template_kwargs={"enable_thinking":False} if self.profile.family=="qwen35" else {}
        text=self.processor.apply_chat_template([{"role":"user","content":content}],
            tokenize=False,add_generation_prompt=True,**template_kwargs)
        kwargs={"text":[text],"return_tensors":"pt"}
        prepared=images
        if self.profile.family=="internvl" and mode=="video":
            vision=getattr(getattr(getattr(self,"model",None),"config",None),"vision_config",None)
            size=getattr(vision,"image_size",448)
            if isinstance(size,(tuple,list)):
                if len(size)!=2 or size[0]!=size[1]:
                    raise ValueError(f"InternVL checkpoint vision grid must be square: {size}")
                size=size[0]
            side=int(size)
            prepared=internvl_video_frames(images,side)
        if self.profile.family!="internvl":
            image_processor=self.processor.image_processor
            # Explicitly size the same pixels for both modes. Video processors
            # otherwise apply a total clip pixel cap that can shrink each frame.
            prepared=budgeted_images(images,image_token_budget,int(image_processor.patch_size),int(image_processor.merge_size))
        if mode=="frames":
            kwargs["images"]=prepared
            if self.profile.family!="internvl":
                kwargs["images_kwargs"]={"do_resize":False}
        else:
            from transformers.video_utils import VideoMetadata
            kwargs["videos"]=[np.stack([np.asarray(im) for im in prepared])]
            metadata=VideoMetadata(total_num_frames=len(prepared),fps=fps,
                                   duration=len(prepared)/fps,frames_indices=list(range(len(prepared))),
                                   width=prepared[0].width,height=prepared[0].height)
            kwargs["videos_kwargs"]={"do_sample_frames":False,"video_metadata":[metadata]}
            # InternVL requires a square, patch-aligned grid for pixel shuffle.
            # The images were letterboxed above; do not resize again.
            kwargs["videos_kwargs"]["do_resize"]=False
        inputs=self.processor(**kwargs)
        record=processor_record(inputs)
        record["prepared_sha256"]=input_digest(prepared)
        record["prepared_sizes"]=[list(im.size) for im in prepared]
        if self.profile.family!="internvl":
            record["requested_image_token_budget"]=image_token_budget
        # Do not claim successful native video input if only text/image
        # tensors were created. Qwen uses temporal grids; InternVL may
        # translate the video to its model-native sequence of visual tiles.
        if mode=="video":
            if "video_grid_thw" in record:
                grids=record["video_grid_thw"]
                patch=int(self.processor.video_processor.temporal_patch_size)
                represented=sum(g[0]*patch for g in grids)
                if represented!=len(images):
                    raise ValueError(f"Video processor represented {represented} frames, expected {len(images)}")
                record["represented_frames"]=represented
                record["temporal_frame_count_verified"]=True
                if "second_per_grid_ts" in record:
                    if any(abs(t-patch/fps)>1e-5 for t in record["second_per_grid_ts"]):
                        raise ValueError("Video processor changed the sampled temporal spacing")
            elif "pixel_values_videos" in record:
                record["temporal_frame_count_verified"]=False
            elif self.profile.family=="internvl" and "pixel_values" in record:
                shape=record["pixel_values"]["shape"]
                represented=shape[0]
                if shape[-2:]!=[prepared[0].height,prepared[0].width]:
                    raise ValueError(f"InternVL video tensor does not preserve the square grid: {shape}")
                record["internvl_video_square"]=prepared[0].width
                if represented!=len(images):
                    raise ValueError(f"InternVL represented {represented} video frames, expected {len(images)}")
                record["represented_frames"]=represented
                record["temporal_frame_count_verified"]=True
            else:
                raise ValueError("Processor did not produce video tensors")
        elif not any(key.startswith("pixel_values") for key in record):
            raise ValueError("Processor did not produce image tensors")
        grid=record.get("video_grid_thw") if mode=="video" else record.get("image_grid_thw")
        if grid is not None and self.profile.family!="internvl":
            patch=int(self.processor.image_processor.patch_size)
            if any(g[1:]!=[prepared[0].height//patch,prepared[0].width//patch] for g in grid):
                raise ValueError("Processor changed the requested spatial grid")
        if grid is not None and self.profile.family!="internvl":
            merge=int(self.processor.image_processor.merge_size)
            record["visual_tokens"]=sum(g[0]*g[1]*g[2]//(merge*merge) for g in grid)
        return inputs,record

    def generate(self, images: list[Any], fps: float, mode: str, prompt: str, *, image_token_budget: int = 768) -> tuple[str, dict[str,Any]]:
        inputs,record=self.prepare(images,fps,mode,prompt,image_token_budget=image_token_budget)
        inputs={k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in inputs.items()}
        from transformers import StoppingCriteriaList
        length=inputs["input_ids"].shape[1]
        stopper=GenerationLoopStopper(self.processor.tokenizer,length)
        # Cosmos is a reasoning checkpoint; allow its answer enough room.
        limit=1536 if self.profile.experimental else 512
        started=time.perf_counter()
        with torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=limit,do_sample=False,
                stopping_criteria=StoppingCriteriaList([stopper]))
        suffix=output[:,length:]
        raw=self.processor.batch_decode(suffix,skip_special_tokens=True)[0]
        return raw,{"input_sha256":input_digest(images),"processor":record,"input_mode":mode,
                    "fps":fps,"frame_count":len(images),"generated_tokens":int(suffix.shape[1]),
                    "loop_stopped":stopper.triggered or generated_loop(suffix[0].tolist(),raw),
                    "token_limit_reached":suffix.shape[1]>=limit,"generation_seconds":time.perf_counter()-started,
                    "structured_output":"prompt_validated"}

    def close(self) -> None:
        self.model=None
        self.processor=None
