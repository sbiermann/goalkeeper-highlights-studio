"""Reconstruct the Qwen2.5-VL processor's actual spatial patches for visual inspection."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def export_processor_images(image_processor: Any, inputs: dict[str, Any], directory: Path, *, deduplicate: bool = False) -> dict[str, Any]:
    """Invert Qwen's merge-ordered flattened patches, not a second resize of the PIL input.

    Store a hash of the exact model-input patches and a uint8 RGB visualization of
    each temporal slice. Unsupported layouts are reported rather than approximated.
    """
    try:
        # Qwen2-VL and Qwen2.5-VL share the same patch layout. Reject other
        # processors even if the tensor dimensions coincidentally match.
        if type(image_processor).__name__ not in {
            "Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast", "Qwen2VLImageProcessorPil",
        }:
            raise ValueError(f"Unsupported image processor: {type(image_processor).__name__}")
        patch = int(image_processor.patch_size)
        temporal = int(image_processor.temporal_patch_size)
        merge = int(image_processor.merge_size)
        grid = inputs["image_grid_thw"].detach().cpu().tolist()
        patches = inputs["pixel_values"].detach().cpu().contiguous()
        values = patches.float().numpy()
        if values.ndim != 2 or values.shape[1] != 3 * temporal * patch * patch:
            raise ValueError(f"Unexpected patch shape: {values.shape}")
        if sum(t * h * w for t, h, w in grid) != values.shape[0]:
            raise ValueError("Grid does not cover pixel_values")
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        offset = 0
        for index, (t, h, w) in enumerate(grid, 1):
            if min(t, h, w) <= 0 or h % merge or w % merge:
                raise ValueError(f"Invalid visual grid: {(t, h, w)}")
            length = t * h * w
            segment = values[offset:offset+length]
            digest = hashlib.sha256(patches[offset:offset+length].view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
            offset += length
            # [grid_t, h/merge, w/merge, merge_h, merge_w, c, temporal, ph, pw]
            rgb = segment.reshape(t, h//merge, w//merge, merge, merge, 3, temporal, patch, patch)
            rgb = rgb.transpose(0, 6, 1, 3, 7, 2, 4, 8, 5).reshape(t*temporal, h*patch, w*patch, 3)
            if image_processor.do_normalize:
                rgb = rgb * np.asarray(image_processor.image_std) + np.asarray(image_processor.image_mean)
            if image_processor.do_rescale:
                rgb = rgb / float(image_processor.rescale_factor)
            rgb = np.rint(rgb).clip(0, 255).astype(np.uint8)
            files = []
            for frame, pixels in enumerate(rgb):
                if deduplicate:
                    # Identical RGB data (including Qwen's duplicated temporal
                    # slice) gets one lossless content-addressed PNG.
                    digest_rgb = hashlib.sha256(str(pixels.shape).encode()+pixels.tobytes()).hexdigest()
                    filename = digest_rgb + ".png"
                else:
                    filename = f"{index:02d}_temporal_{frame:02d}.png"
                if not deduplicate or not (directory / filename).is_file():
                    Image.fromarray(pixels).save(directory / filename)
                files.append(filename)
            rows.append({"frame": index, "grid_thw": [t,h,w], "size": [w*patch,h*patch],
                         "visual_tokens": length//(merge*merge), "pixel_values_sha256": digest,
                         "previews": files})
        return {"status": "ok", "method": "inverse_actual_pixel_values", "dtype": str(patches.dtype),
                "pixel_values_shape": list(patches.shape), "frames": rows}
    except Exception as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
