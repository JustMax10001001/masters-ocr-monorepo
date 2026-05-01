"""HTR wrappers with disk cache."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import gc
from typing import Callable

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_trocr_model(model_id: str, device: str):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    return processor, model


def load_trocr_cyrillic(device: str):
    return load_trocr_model("microsoft/trocr-large-handwritten", device)


def load_kraken_segmenter():
    from kraken.lib import vgsl
    from importlib import resources as pkg_resources
    import kraken

    print("[kraken] Loading segmentation model...")
    model_path = pkg_resources.files(kraken).joinpath("blla.mlmodel")
    return vgsl.TorchVGSLModel.load_model(model_path)


def segment_lines_kraken(image: Image.Image, seg_model) -> list[Image.Image]:
    """Segment a page image into line crops using kraken blla."""
    from kraken import blla

    result = blla.segment(image, model=seg_model)
    crops = []
    for line in result.lines:
        boundary = line.boundary
        xs = [p[0] for p in boundary]
        ys = [p[1] for p in boundary]
        box = (
            max(0, min(xs)),
            max(0, min(ys)),
            min(image.width, max(xs)),
            min(image.height, max(ys)),
        )
        crop = image.crop(box)
        if crop.width > 0 and crop.height > 0:
            crops.append(crop)
    return crops


def load_ukr_convtext(device: str, token: Optional[str] = None):
    import torch
    from transformers import AutoModel, AutoProcessor

    model_id = "Valerii02/ukr-htr-convtext"
    dtype = torch.float16 if device == "cuda" else torch.float32
    kwargs = dict(trust_remote_code=True, torch_dtype=dtype)
    if token:
        kwargs["token"] = token
    processor = AutoProcessor.from_pretrained(model_id, **kwargs)
    model = AutoModel.from_pretrained(model_id, **kwargs).to(device)
    model.eval()
    return processor, model


# ---------------------------------------------------------------------------
# Line splitting for ukr-convtext
# ---------------------------------------------------------------------------

def split_page_into_strips(image: Image.Image) -> list[Image.Image]:
    """Split page into text-line strips via horizontal projection profile."""
    gray = np.array(image.convert("L"))
    h, w = gray.shape
    # invert: dark pixels (text) become high values
    inv = 255 - gray
    profile = inv.mean(axis=1)

    # Smooth with a kernel ~3% of page height to bridge intra-line gaps
    k = max(7, h // 35)
    kernel = np.ones(k) / k
    smooth = np.convolve(profile, kernel, mode="same")

    # Find local minima with a lookahead of ~2% of page height.
    # This handles documents where inter-line contrast is small.
    lookahead = max(8, h // 50)
    min_gap = max(20, h // 35)  # minimum strip height (~3% of page)

    cuts = [0]
    for y in range(lookahead, h - lookahead):
        window = smooth[y - lookahead: y + lookahead + 1]
        if smooth[y] == window.min():
            if y - cuts[-1] >= min_gap:
                cuts.append(y)
    cuts.append(h)

    TARGET_H = 64
    TARGET_W = 3072
    min_strip_h = max(8, h // 60)

    strips = []
    for i in range(len(cuts) - 1):
        y0, y1 = cuts[i], cuts[i + 1]
        if y1 - y0 < min_strip_h:
            continue
        strip = image.crop((0, y0, w, y1))
        ratio = TARGET_H / strip.height
        new_w = min(int(strip.width * ratio), TARGET_W)
        strip = strip.resize((new_w, TARGET_H), Image.LANCZOS)
        canvas = Image.new("RGB", (TARGET_W, TARGET_H), (255, 255, 255))
        canvas.paste(strip, (0, 0))
        strips.append(canvas)

    if not strips:
        # fallback: equally spaced lines
        est_line_h = max(32, h // 25)
        for y0 in range(0, h, est_line_h):
            y1 = min(y0 + est_line_h, h)
            strip = image.crop((0, y0, w, y1))
            new_w = min(int(strip.width * TARGET_H / strip.height), TARGET_W)
            strip = strip.resize((new_w, TARGET_H), Image.LANCZOS)
            canvas = Image.new("RGB", (TARGET_W, TARGET_H), (255, 255, 255))
            canvas.paste(strip, (0, 0))
            strips.append(canvas)

    return strips


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_ocr_trocr(image: Image.Image, processor, model, device: str, seg_model=None, batch_size: int = 32) -> str:
    import torch

    if seg_model is not None:
        crops = segment_lines_kraken(image, seg_model)
        if not crops:
            return ""
        lines = []
        for i in range(0, len(crops), batch_size):
            batch = crops[i : i + batch_size]
            pixel_values = processor(images=batch, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                ids = model.generate(pixel_values)
            lines.extend(processor.batch_decode(ids, skip_special_tokens=True))
        return "\n".join(lines)
    else:
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            ids = model.generate(pixel_values)
        return processor.batch_decode(ids, skip_special_tokens=True)[0]


def run_ocr_convtext(image: Image.Image, processor, model, device: str) -> str:
    import torch

    strips = split_page_into_strips(image)
    lines = []
    for i, strip in enumerate(strips):
        inputs = processor(images=strip, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=model.dtype if hasattr(model, "dtype") else None)
        with torch.no_grad():
            output = model(pixel_values=pixel_values)
        text = processor.batch_decode(output.logits)[0]
        lines.append(text)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class OcrCache:
    def __init__(self, path: str, disabled: bool = False):
        self.path = Path(path)
        self.disabled = disabled
        self._data: dict[str, str] = {}
        if not disabled and self.path.exists():
            with open(self.path) as f:
                self._data = json.load(f)

    def _key(self, model_name: str, page_index: int) -> str:
        return f"{model_name}::{page_index}"

    def get(self, model_name: str, page_index: int) -> Optional[str]:
        if self.disabled:
            return None
        return self._data.get(self._key(model_name, page_index))

    def set(self, model_name: str, page_index: int, text: str) -> None:
        if self.disabled:
            return
        self._data[self._key(model_name, page_index)] = text

    def flush(self) -> None:
        if self.disabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_ocr_all_pages(
    get_image: Callable[[int], Image.Image],
    n_pages: int,
    model_name: str,
    cache: OcrCache,
    device: str,
    token: Optional[str] = None,
) -> list[str]:
    from tqdm import tqdm

    results: list[Optional[str]] = [None] * n_pages
    print(f"[ocr] Loading model '{model_name}'...")
    if model_name == "trocr-cyrillic":
        processor, model = load_trocr_cyrillic(device)
        run_fn = lambda img: run_ocr_trocr(img, processor, model, device)
    elif model_name == "cyrillic-trocr":
        processor, model = load_trocr_model("cyrillic-trocr/trocr-handwritten-cyrillic", device)
        seg_model = load_kraken_segmenter()
        run_fn = lambda img: run_ocr_trocr(img, processor, model, device, seg_model=seg_model)
    elif model_name == "ukr-htr-convtext":
        processor, model = load_ukr_convtext(device, token)
        run_fn = lambda img: run_ocr_convtext(img, processor, model, device)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    for i in tqdm(range(n_pages), desc="OCR pages"):
        img = get_image(i)
        text = run_fn(img)
        del img  # free image memory immediately
        results[i] = text
        cache.set(model_name, i, text)
        cache.flush()

    # Free model weights from RAM/VRAM
    del run_fn, model, processor
    gc.collect()
    try:
        import torch
        if device == "cuda":
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return results  # type: ignore[return-value]
