import torch
from PIL import Image

from src.models.components.wandb_prediction_logger import WandbPredictionLoggerMixin
from src.structs.test_lyst import TestLystBatch


class LystyMatchingModule(WandbPredictionLoggerMixin):
    MODEL_ID = "cyrillic-trocr/trocr-handwritten-cyrillic"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def __init__(self):
        super().__init__()
        self._seg_model = None
        self._processor = None
        self._model = None

    def setup(self, stage: str | None = None) -> None:
        from importlib import resources as pkg_resources
        import kraken
        from kraken.lib import vgsl
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self._seg_model = vgsl.TorchVGSLModel.load_model(
            pkg_resources.files(kraken).joinpath("blla.mlmodel")
        )
        dtype = torch.float16 if self.DEVICE == "cuda" else torch.float32
        self._processor = TrOCRProcessor.from_pretrained(self.MODEL_ID)
        self._model = VisionEncoderDecoderModel.from_pretrained(
            self.MODEL_ID, torch_dtype=dtype
        ).to(self.DEVICE)
        self._model.eval()

    def _segment(self, image: Image.Image) -> list[Image.Image]:
        from kraken import blla
        result = blla.segment(image, model=self._seg_model)
        crops = []
        for line in result.lines:
            xs = [p[0] for p in line.boundary]
            ys = [p[1] for p in line.boundary]
            box = (max(0, min(xs)), max(0, min(ys)),
                   min(image.width, max(xs)), min(image.height, max(ys)))
            crop = image.crop(box)
            if crop.width > 0 and crop.height > 0:
                crops.append(crop)
        return crops

    def _trocr_batch(self, crops: list[Image.Image]) -> list[str]:
        px = self._processor(images=crops, return_tensors="pt").pixel_values.to(self.DEVICE)
        with torch.no_grad():
            ids = self._model.generate(px)
        return self._processor.batch_decode(ids, skip_special_tokens=True)

    def predict_batch(self, images: list[Image.Image]) -> list[str]:
        results = []
        for image in images:
            crops = self._segment(image)
            lines = self._trocr_batch(crops) if crops else []
            results.append("\n".join(lines))
        return results

    def predict_single_image(self, image: Image.Image) -> str:
        return self.predict_batch([image])[0]

    def test_step(self, batch: TestLystBatch, batch_idx: int) -> None:
        """Process a batch during testing."""
        images, targets = batch
        predictions = self.predict_batch([self._tensor_to_pil(img) for img in images])
        self._log_predictions_batch(predictions, list(targets))
        self.log(
            "test/samples_processed",
            float(batch_idx + 1),
            on_step=True,
            on_epoch=False,
            prog_bar=True,
        )

    @staticmethod
    def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
        """Convert a (C, H, W) float tensor in [0, 1] to a PIL Image."""
        uint8 = (image * 255).clip(0, 255).to(torch.uint8)
        return Image.fromarray(uint8.permute(1, 2, 0).cpu().numpy())
