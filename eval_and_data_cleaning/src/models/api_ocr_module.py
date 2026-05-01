"""API-backed OCR evaluation module using OpenRouter.

All three cloud models (Gemini, ChatGPT, Mistral) are accessed through a
single OpenAI-compatible endpoint at ``https://openrouter.ai/api/v1``.
Only one credential is required: ``OPENROUTER_API_KEY`` in the ``.env`` file.
"""

import base64
import io
import os
from multiprocessing.pool import ThreadPool
from typing import Any

import torch
from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI

from src.models.components.wandb_prediction_logger import WandbPredictionLoggerMixin
from src.structs.test_lyst import TestLystBatch

load_dotenv()

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class ApiOcrModule(WandbPredictionLoggerMixin):
    """OCR evaluation module backed by an OpenRouter-hosted vision-language model.

    The same class drives Gemini, ChatGPT, and Mistral — only ``model_name``
    differs between Hydra configs.

    Args:
        model_name: OpenRouter model identifier, e.g. ``"google/gemini-2.0-flash"``,
            ``"openai/gpt-4o"``, or ``"mistralai/mistral-small-latest"``.
        prompt: Text instruction appended after the image in the user turn.
        max_tokens: Maximum tokens to generate per image.
        extra_body: Optional extra fields forwarded verbatim in the request body
            (e.g. ``{"provider": {"order": ["Google"]}}``)
    """

    def __init__(
        self,
        model_name: str,
        prompt: str = "Прочитай рукописний текст з зображення",
        max_tokens: int = 1024,
        workers: int = 16,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.model_name = model_name
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.workers = workers
        self.extra_body = extra_body or {}

        api_key = os.environ["OPENROUTER_API_KEY"]
        self._client = OpenAI(api_key=api_key, base_url=_OPENROUTER_BASE_URL)

    # ------------------------------------------------------------------ #
    # Image helpers                                                        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _tensor_to_b64(image: torch.Tensor) -> str:
        """Convert a (C, H, W) float tensor in [0, 1] to a base-64 PNG data-URL."""
        uint8 = (image * 255).clip(0, 255).to(torch.uint8)
        pil = Image.fromarray(uint8.permute(1, 2, 0).cpu().numpy())
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    # ------------------------------------------------------------------ #
    # Inference                                                            #
    # ------------------------------------------------------------------ #

    def _call_api(self, image: torch.Tensor) -> str:
        """Send a single image to the OpenRouter API and return the raw text."""
        data_url = self._tensor_to_b64(image)
        try:
            response = self._client.chat.completions.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": self.prompt},
                        ],
                    }
                ],
                extra_body=self.extra_body or None,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as e:
            print(f"WARNING: Failed to call API, returning empty string: {e}")
            return ""

    def predict_batch(self, images: list[torch.Tensor]) -> list[str]:
        """Run OCR inference on a batch of image tensors concurrently.

        Requests are sent in parallel via a ``ThreadPool`` (I/O-bound;
        thread-safe OpenAI client).  ``ThreadPool.map`` preserves input order.
        """
        with ThreadPool(processes=min(self.workers, len(images))) as pool:
            return pool.map(self._call_api, images)

    # ------------------------------------------------------------------ #
    # Lightning test loop                                                  #
    # ------------------------------------------------------------------ #

    def test_step(self, batch: TestLystBatch, batch_idx: int) -> None:
        """Process a batch during testing."""
        images, targets = batch
        predictions = self.predict_batch(list(images))
        self._log_predictions_batch(predictions, list(targets))
        self.log(
            "test/samples_processed",
            float(batch_idx + 1),
            on_step=True,
            on_epoch=False,
            prog_bar=True,
        )
