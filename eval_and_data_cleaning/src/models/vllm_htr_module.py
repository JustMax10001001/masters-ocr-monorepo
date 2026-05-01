import os

os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from vllm import SamplingParams
from vllm.model_executor.models.deepseek_ocr import NoRepeatNGramLogitsProcessor
import base64
import io
from typing import Any

import torch
from PIL import Image

from src.models.components.wandb_prediction_logger import WandbPredictionLoggerMixin
from src.structs.test_lyst import TestLystBatch


class VllmHTRModule(WandbPredictionLoggerMixin):
    """HTR evaluation module backed by vLLM offline inference engine.

    Uses ``vllm.LLM`` for continuous-batching inference on vision-language
    models.  The heavy ``LLM`` object is created lazily inside ``setup()`` so
    that Lightning's init/setup lifecycle is respected and the process group
    does not call the GPU before it is ready.

    Args:
        model_name: HuggingFace model identifier understood by vLLM.
        prompt: Text instruction appended after each image in the user turn.
        trust_remote_code: Passed through to ``vllm.LLM``.
        max_model_len: Override the model's default context length (tokens).
            ``None`` lets vLLM pick automatically.
        gpu_memory_utilization: Fraction of GPU VRAM to allocate for the KV
            cache (0–1).  Defaults to 0.90.
        tensor_parallel_size: Number of GPUs over which the model is tensor-
            parallelised.  1 means single-GPU.
        sampling_params: Extra keyword arguments forwarded verbatim to
            ``vllm.SamplingParams`` (e.g. ``temperature``, ``top_p``,
            ``max_tokens``).
    """

    def __init__(
        self,
        model_name: str,
        prompt: str = "OCR:",
        trust_remote_code: bool = True,
        max_model_len: int = -1,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 1,
        data_parallel_size: int = 1,
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.model_name = model_name
        self.prompt = prompt
        self.trust_remote_code = trust_remote_code
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self.data_parallel_size = data_parallel_size
        self.sampling_params = sampling_params or {}

        # Populated in setup().
        self._llm: Any | None = None
        self._sp: Any | None = SamplingParams(**self.sampling_params)

    # ------------------------------------------------------------------
    # Lightning lifecycle
    # ------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        """Instantiate the vLLM engine and SamplingParams."""
        if self._llm is not None:
            return

        from vllm import LLM
        from vllm.config import AttentionConfig
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        llm_kwargs: dict[str, Any] = dict(
            model=self.model_name,
            trust_remote_code=self.trust_remote_code,
            gpu_memory_utilization=self.gpu_memory_utilization,
            tensor_parallel_size=self.tensor_parallel_size,
            data_parallel_size=self.data_parallel_size,
            disable_custom_all_reduce=True,
        )
        if self.max_model_len is not None:
            llm_kwargs["max_model_len"] = self.max_model_len

        attention_config = None
        if "deepseek" in self.model_name:
            attention_config = AttentionConfig(backend=AttentionBackendEnum.FLASHINFER)

        self._llm = LLM(
            attention_config=attention_config,
#            mm_processor_kwargs={"do_pan_and_scan":True},
            **llm_kwargs,
        )

    # ------------------------------------------------------------------
    # Image helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
        """Convert a (C, H, W) float tensor in [0, 1] to a PIL Image."""
        uint8 = (image * 255).clip(0, 255).to(torch.uint8)
        return Image.fromarray(uint8.permute(1, 2, 0).cpu().numpy())

    @staticmethod
    def _pil_to_b64(image: Image.Image) -> str:
        """Encode a PIL Image as a base-64 PNG data-URL string."""
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _build_chat_inputs(self, images: list[torch.Tensor]) -> list[dict[str, Any]]:
        """Build vLLM chat-completion dicts for a list of image tensors."""
        inputs = []
        for img in images:
            pil = self._tensor_to_pil(img)
            b64_url = self._pil_to_b64(pil)
            inputs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": b64_url}},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            )
        return inputs

    def predict_batch(self, images: list[torch.Tensor]) -> list[str]:
        """Run HTR inference on a batch of image tensors (each C, H, W in [0, 1]).

        Args:
            images: List of float tensors with shape ``(C, H, W)`` in ``[0, 1]``.

        Returns:
            List of predicted strings, one per input image.
        """
        assert self._llm is not None, "Call setup() before predict_batch()."

        chat_inputs = self._build_chat_inputs(images)
        # vLLM's chat() accepts a list of conversations; wrap each message in a list.
        conversations = [[msg] for msg in chat_inputs]

        outputs = self._llm.chat(
            conversations, sampling_params=self._sp, use_tqdm=False
        )

        results: list[str] = []
        for out in outputs:
            text = out.outputs[0].text if out.outputs else ""
            results.append(text.strip())
        return results

    def predict_single_image(self, image: torch.Tensor) -> str:
        """Run HTR inference on a single image tensor (C, H, W) in [0, 1]."""
        return self.predict_batch([image])[0]

    # ------------------------------------------------------------------
    # Lightning test loop
    # ------------------------------------------------------------------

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
