import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from transformers import AutoProcessor
from typing import Any

from src.models.components.wandb_prediction_logger import WandbPredictionLoggerMixin
from src.structs.test_lyst import TestLystBatch


class HfHTRModule(WandbPredictionLoggerMixin):
    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = True,
        prompt: str = "OCR:",
        compile: bool = False,
        generation_args: dict[str, Any] | None = None,
    ) -> None:
        """HTR evaluation module backed by a HuggingFace causal-LM.

        Args:
            model_name: HuggingFace model identifier.
            trust_remote_code: Passed through to ``from_pretrained``.
            prompt: Text prompt appended after each image.
            compile: Whether to ``torch.compile`` the model.
            data_parallel: When ``True``, wraps the model in
                ``nn.DataParallel`` so every forward pass splits the batch
                evenly across all available CUDA GPUs.
        """
        super().__init__()
        self.save_hyperparameters(ignore=["model", "processor"])

        self.model_name = model_name
        self.trust_remote_code = trust_remote_code
        self.prompt = prompt
        self.compile = compile
        self.generation_args = generation_args

        self.processor: AutoProcessor | None = None
        self.model: list[nn.Module] = []

    @property
    def _generate_model(self) -> nn.Module:
        """Unwrapped model suitable for calling ``.generate()``."""
        return self.model[0]

    def setup(self, stage: str | None = None) -> None:
        """Load model and processor, optionally wrap in DataParallel."""
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )

        if self.model is None:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
            )
            model.eval()

            if self.compile:
                model = torch.compile(model)

            self.model = [model]

    def _process_image(self, image: Image.Image | np.ndarray) -> Image.Image:
        """Convert image to PIL format if needed."""
        if isinstance(image, np.ndarray):
            return Image.fromarray(image)
        return image

    def predict_single_image(self, image: torch.Tensor) -> str:
        """Run HTR inference on a single image tensor (C, H, W) in [0, 1] range."""
        return self.predict_batch([image])[0]

    def predict_batch(self, images: list[torch.Tensor]) -> list[str]:
        """Run HTR inference on a batch of image tensors (each C, H, W in [0, 1]).

        When ``data_parallel=True`` the inputs are scattered across all GPUs
        automatically by ``nn.DataParallel`` during the forward pass, and
        outputs are gathered back to GPU 0.

        Note: ``model.generate()`` is not natively supported by
        ``nn.DataParallel``.  We therefore call ``generate()`` on the
        *unwrapped* module (``_generate_model``) while still benefiting from
        DataParallel for the internal forward passes triggered by ``generate``.

        Args:
            images: List of float tensors with shape (C, H, W) in [0, 1] range.

        Returns:
            List of predicted strings, one per input image.
        """
        batch_messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": (img * 255).clip(0, 255).to(torch.uint8),
                        },
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]
            for img in images
        ]

        inputs = self.processor.apply_chat_template(
            batch_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        ).to(self._generate_model.device)

        input_len = inputs["input_ids"].shape[1]
        n_gpus = torch.cuda.device_count() if self.data_parallel else 1
        print(
            f"Batch size: {len(images)}, Input tokens: {input_len}, GPUs: {n_gpus}"
        )

        with torch.inference_mode():
            generated_ids = self._generate_model.generate(
                **inputs,
                **(self.generation_args if self.generation_args else {}),
            )

        new_tokens = generated_ids[:, input_len:]
        predicted_texts = self.processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
        )
        return [t.strip() for t in predicted_texts]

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
