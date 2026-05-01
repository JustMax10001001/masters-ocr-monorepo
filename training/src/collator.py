from __future__ import annotations
from transformers.data.data_collator import DataCollatorMixin
import logging

import io
import math
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image, ImageOps
from torch.nn.utils.rnn import pad_sequence

log = logging.getLogger(__name__)


@dataclass
class DeepSeekOCR2DataCollator(DataCollatorMixin):
    """Collate DeepSeek-OCR-2 samples into GPU-ready batches.

    Parameters
    ----------
    tokenizer:
        The tokenizer returned by :func:`~src.model.load_model_and_tokenizer`.
    model:
        The loaded (LoRA-patched) model.
    image_size:
        Patch resolution for dynamic crops (default 768).
    base_size:
        Resolution for the global view image (default 1024).
    crop_mode:
        When ``True`` (Gundam mode) large images are split into patches.
    train_on_responses_only:
        When ``True`` (default) user-prompt tokens are masked in ``labels``.
    """

    tokenizer: Any
    model: Any
    image_size: int = 768
    base_size: int = 1024
    crop_mode: bool = True
    image_token_id: int = 128815
    train_on_responses_only: bool = True

    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        image_size: int = 768,
        base_size: int = 1024,
        crop_mode: bool = True,
        max_length: int = 2048,
        train_on_responses_only: bool = True,
    ):
        from deepseek_ocr2.modeling_deepseekocr2 import (
            BasicImageTransform,
            dynamic_preprocess,
            text_encode,
        )

        self._text_encode = text_encode
        self._dynamic_preprocess = dynamic_preprocess

        self.tokenizer = tokenizer
        self.model = model
        self.image_size = image_size
        self.base_size = base_size
        self.crop_mode = crop_mode
        self.image_token_id = 128815
        self.dtype = model.dtype
        self.max_length = max_length
        self.train_on_responses_only = train_on_responses_only

        self.image_transform = BasicImageTransform(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            normalize=True,
        )
        self.patch_size = 16
        self.downsample_ratio = 4

        if hasattr(tokenizer, "bos_token_id") and tokenizer.bos_token_id is not None:
            self.bos_id: int = tokenizer.bos_token_id
        else:
            self.bos_id = 0

    def _deserialize_image(self, image_data: Any) -> Image.Image:
        """Convert ``bytes`` dicts or PIL Images to RGB PIL Images."""
        if isinstance(image_data, Image.Image):
            return image_data.convert("RGB")
        if isinstance(image_data, dict):
            if "bytes" in image_data:
                return Image.open(io.BytesIO(image_data["bytes"])).convert("RGB")
            if "atlas_pages" in image_data:
                pages = [self._deserialize_image(p) for p in image_data["atlas_pages"]]
                if not pages:
                    raise ValueError("No pages provided in atlas_pages.")
                widths, heights = zip(*(p.size for p in pages))
                atlas = Image.new("RGB", (max(widths), sum(heights)))
                y_offset = 0
                for p in pages:
                    atlas.paste(p, (0, y_offset))
                    y_offset += p.size[1]
                return atlas
        raise ValueError(f"Unsupported image format: {type(image_data)}")

    def _process_image(
        self,
        image: Image.Image,
    ) -> tuple[list, list, list, list, tuple[int, int]]:
        """Process a single image; returns tensors + token placeholder list."""
        images_list: list = []
        images_crop_list: list = []
        images_spatial_crop: list = []

        if self.crop_mode:
            if image.size[0] <= 768 and image.size[1] <= 768:
                crop_ratio = (1, 1)
                images_crop_raw: list = []
            else:
                images_crop_raw, crop_ratio = self._dynamic_preprocess(
                    image,
                    min_num=2,
                    max_num=6,
                    image_size=self.image_size,
                    use_thumbnail=False,
                )

            global_view = ImageOps.pad(
                image,
                (self.base_size, self.base_size),
                color=tuple(int(x * 255) for x in self.image_transform.mean),
            )
            images_list.append(self.image_transform(global_view).to(self.dtype))

            width_crop_num, height_crop_num = crop_ratio
            images_spatial_crop.append([width_crop_num, height_crop_num])

            if width_crop_num > 1 or height_crop_num > 1:
                for crop_img in images_crop_raw:
                    images_crop_list.append(
                        self.image_transform(crop_img).to(self.dtype)
                    )

            num_q = math.ceil((self.image_size // self.patch_size) / self.downsample_ratio)
            num_q_base = math.ceil((self.base_size // self.patch_size) / self.downsample_ratio)

            tokenized_image: list[int] = ([self.image_token_id] * num_q_base) * num_q_base
            tokenized_image += [self.image_token_id]

            if width_crop_num > 1 or height_crop_num > 1:
                tokenized_image += (
                    [self.image_token_id] * (num_q * width_crop_num)
                ) * (num_q * height_crop_num)

        else:  # crop_mode = False
            crop_ratio = (1, 1)
            images_spatial_crop.append([1, 1])

            if self.base_size <= 768:
                resized = image.resize((self.base_size, self.base_size), Image.LANCZOS)
                images_list.append(self.image_transform(resized).to(self.dtype))
            else:
                global_view = ImageOps.pad(
                    image,
                    (self.base_size, self.base_size),
                    color=tuple(int(x * 255) for x in self.image_transform.mean),
                )
                images_list.append(self.image_transform(global_view).to(self.dtype))

            num_q = math.ceil((self.base_size // self.patch_size) / self.downsample_ratio)
            tokenized_image = ([self.image_token_id] * num_q) * num_q
            tokenized_image += [self.image_token_id]

        return images_list, images_crop_list, images_spatial_crop, tokenized_image, crop_ratio

    def _process_single_sample(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Turn a conversation ``messages`` list into model inputs."""
        # 1. Collect PIL images from all messages
        images: list[Image.Image] = []
        for msg in messages:
            for img_data in msg.get("images", []):
                if img_data is not None:
                    images.append(self._deserialize_image(img_data))

        if not images:
            raise ValueError("No images found in sample.")

        tokenized_str: list[int] = []
        images_seq_mask: list[bool] = []
        images_list: list = []
        images_crop_list: list = []
        images_spatial_crop: list = []

        prompt_token_count = -1
        assistant_started = False
        image_idx = 0

        # BOS token
        tokenized_str.append(self.bos_id)
        images_seq_mask.append(False)

        for msg in messages:
            role: str = msg["role"]
            content: str = msg["content"]

            if role == "<|Assistant|>":
                if not assistant_started:
                    prompt_token_count = len(tokenized_str)
                    assistant_started = True
                content = f"{content.strip()} {self.tokenizer.eos_token}"

            text_splits = content.split("<image>")

            for i, text_seg in enumerate(text_splits):
                tok_seg = self._text_encode(
                    self.tokenizer, text_seg, bos=False, eos=False
                )
                if len(tok_seg) > self.max_length:
                    print(f"Tokenized text segment is longer than max_length: {len(tok_seg)} > {self.max_length}")
                    print(f"{len(tokenized_str)=}")
                    tok_seg = tok_seg[:self.max_length]
                
                tokenized_str.extend(tok_seg)
                images_seq_mask.extend([False] * len(tok_seg))

                if i < len(text_splits) - 1:
                    if image_idx >= len(images):
                        raise ValueError(
                            "Data mismatch: <image> token but no corresponding image."
                        )
                    img = images[image_idx]
                    img_list, crop_list, spatial_crop, tok_img, _ = self._process_image(img)

                    images_list.extend(img_list)
                    images_crop_list.extend(crop_list)
                    images_spatial_crop.extend(spatial_crop)

                    tokenized_str.extend(tok_img)
                    images_seq_mask.extend([True] * len(tok_img))
                    image_idx += 1

        if image_idx != len(images):
            raise ValueError(
                f"Data mismatch: {len(images)} images but {image_idx} <image> tokens used."
            )

        if not assistant_started:
            prompt_token_count = len(tokenized_str)

        images_ori = torch.stack(images_list, dim=0)
        images_spatial_crop_tensor = torch.tensor(images_spatial_crop, dtype=torch.long)

        if images_crop_list:
            images_crop = torch.stack(images_crop_list, dim=0)
        else:
            images_crop = torch.zeros(
                (1, 3, self.base_size, self.base_size), dtype=self.dtype
            )

        return {
            "input_ids": torch.tensor(tokenized_str, dtype=torch.long),
            "images_seq_mask": torch.tensor(images_seq_mask, dtype=torch.bool),
            "images_ori": images_ori,
            "images_crop": images_crop,
            "images_spatial_crop": images_spatial_crop_tensor,
            "prompt_token_count": prompt_token_count,
        }

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate a list of conversation samples into a padded batch."""
        batch_data: list[dict[str, Any]] = []

        for feature in features:
            try:
                processed = self._process_single_sample(feature["messages"])
                batch_data.append(processed)
            except Exception as exc:  # noqa: BLE001
                print(f"[collator] Skipping sample due to error: {exc}")

        if not batch_data:
            raise ValueError("No valid samples in batch.")

        input_ids_list = [item["input_ids"] for item in batch_data]
        mask_list = [item["images_seq_mask"] for item in batch_data]
        prompt_token_counts = [item["prompt_token_count"] for item in batch_data]

        input_ids = pad_sequence(
            input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        images_seq_mask = pad_sequence(mask_list, batch_first=True, padding_value=False)

        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        labels[images_seq_mask] = -100

        if self.train_on_responses_only:
            for idx, prompt_count in enumerate(prompt_token_counts):
                if prompt_count > 0:
                    labels[idx, :prompt_count] = -100

        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        images_batch = [
            (item["images_crop"], item["images_ori"]) for item in batch_data
        ]
        images_spatial_crop = torch.cat(
            [item["images_spatial_crop"] for item in batch_data], dim=0
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "images": images_batch,
            "images_seq_mask": images_seq_mask,
            "images_spatial_crop": images_spatial_crop,
        }

@dataclass
class HFProcessorDataCollator(DataCollatorMixin):
    """Data collator using standard HuggingFace Processor API for native VLM processing."""
    
    processor: Any
    train_on_responses_only: bool = True
    max_length: int | None = 2048
    
    def _format_content_for_hf(self, content: str) -> list[dict]:
        """Convert string with <image> tags into HF VLM list-of-dicts format."""
        parts = content.split("<image>")
        formatted = []
        for i, part in enumerate(parts):
            if part:
                formatted.append({"type": "text", "text": part})
            if i < len(parts) - 1:
                formatted.append({"type": "image"})
        return formatted

    def _map_roles(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            role = m["role"]
            if role == "<|User|>": role = "user"
            elif role in ("<|Assistant|>", "assistant"): role = "assistant"
            
            # Format content to list of dicts for the processor
            # Check if it's already a list, if not, parse it
            content = m["content"]
            if isinstance(content, str):
                content = self._format_content_for_hf(content)
                
            out.append({"role": role, "content": content})
        return out

    def _deserialize_image(self, image_data: Any) -> Image.Image:
        """Convert ``bytes`` dicts or PIL Images to RGB PIL Images."""
        if isinstance(image_data, Image.Image):
            return image_data.convert("RGB")
        if isinstance(image_data, dict):
            if "bytes" in image_data:
                return Image.open(io.BytesIO(image_data["bytes"])).convert("RGB")
            if "atlas_pages" in image_data:
                pages = [self._deserialize_image(p) for p in image_data["atlas_pages"]]
                if not pages:
                    raise ValueError("No pages provided in atlas_pages.")
                widths, heights = zip(*(p.size for p in pages))
                atlas = Image.new("RGB", (max(widths), sum(heights)))
                y_offset = 0
                for p in pages:
                    atlas.paste(p, (0, y_offset))
                    y_offset += p.size[1]
                return atlas
        raise ValueError(f"Unsupported image format: {type(image_data)} : {image_data=}")

    def _find_subsequence(self, sequence_ids: list[int], subseq_ids: list[int]) -> int:
        n = len(subseq_ids)
        for i in range(len(sequence_ids) - n + 1):
            if sequence_ids[i:i+n] == subseq_ids:
                return i + n
        return -1

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = []
        images_list = []
        
        for feature in features:
            messages = self._map_roles(feature["messages"])
            
            # Apply chat template
            try:
                # HF processors prefer generating text first from template
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            except Exception as e:
                # Fallback if chat template doesn't support the list of dicts format
                # We revert content to string with <image> tokens
                string_messages = []
                for m in messages:
                    str_content = ""
                    for c in m["content"]:
                        if c["type"] == "text":
                            str_content += c["text"]
                        elif c["type"] == "image":
                            str_content += "<image>"
                    string_messages.append({"role": m["role"], "content": str_content})
                text = self.processor.apply_chat_template(string_messages, tokenize=False, add_generation_prompt=False)
                
            texts.append(text)
            
            if "images" in feature:
                feature_images = feature["images"]
                if not isinstance(feature_images, list):
                    feature_images = [feature_images]
                # Remove None from images and deserialize
                imgs = [self._deserialize_image(img) for img in feature_images if img is not None]
                images_list.append(imgs)
            else:
                images_list.append([])
                
        # Batch preparation using Processor
        kwargs = {"text": texts, "return_tensors": "pt", "padding": True}
        if any(len(imgs) > 0 for imgs in images_list):
            kwargs["images"] = images_list
            
        batch = self.processor(**kwargs)

        seq_len = batch["input_ids"].shape[1]
        
        # SFTTrainer requires labels
        labels = batch["input_ids"].clone()
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        
        if self.train_on_responses_only:
            # Dynamically identify the assistant generation header injected by the chat template
            msg = [{"role": "user", "content": ""}]
            with_gen = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            without_gen = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
            header = with_gen[len(without_gen):]
            header_ids = self.processor.tokenizer.encode(header, add_special_tokens=False)

            for i in range(len(features)):
                seq_ids = batch["input_ids"][i].tolist()
                # Find the EXACT token location where the assistant response begins
                idx = self._find_subsequence(seq_ids, header_ids)
                if idx != -1:
                    labels[i, :idx] = -100

                    if self.max_length is None:
                        continue
                    
                    # Crop response if it exceeds max_length
                    prompt_len = idx + len(header_ids)
                    content_len = batch["attention_mask"][i].sum().item() if "attention_mask" in batch else seq_len
                    is_left_padded = (batch["attention_mask"][i, 0] == 0) if ("attention_mask" in batch and seq_len > content_len) else False
                    pad_len = seq_len - content_len if is_left_padded else 0
                    
                    keep_idx = max(prompt_len, pad_len + self.max_length)
                    if keep_idx < seq_len:
                        batch["input_ids"][i, keep_idx:] = self.processor.tokenizer.pad_token_id
                        if "attention_mask" in batch:
                            batch["attention_mask"][i, keep_idx:] = 0
                        labels[i, keep_idx:] = -100
                        log.info(f"Cropped response for sequence {i}. Content length reduced to {keep_idx - pad_len}")
                else:
                    log.warning("Could not find generation prompt header in sequence. Masking may be incorrect.")
                
        batch["labels"] = labels
        return batch
