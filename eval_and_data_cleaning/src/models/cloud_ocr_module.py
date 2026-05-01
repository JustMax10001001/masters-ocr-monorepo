import io
import os
from abc import ABC

import torch
from PIL import Image
from dotenv import load_dotenv
from google.cloud import vision
from google.oauth2 import service_account

from src.models.components.wandb_prediction_logger import WandbPredictionLoggerMixin
from src.structs.test_lyst import TestLystBatch

load_dotenv()


class CloudOcrModule(WandbPredictionLoggerMixin, ABC):
    def __init__(self) -> None:
        super().__init__()

        credentials = service_account.Credentials.from_service_account_info({
            "type": "service_account",
            "project_id": os.environ["GOOGLE_PROJECT_ID"],
            "private_key_id": os.environ["GOOGLE_PRIVATE_KEY_ID"],
            "private_key": os.environ["GOOGLE_PRIVATE_KEY"].replace("\\n", "\n"),
            "client_email": os.environ["GOOGLE_CLIENT_EMAIL"],
            "client_id": os.environ["GOOGLE_CLIENT_ID"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
            "client_x509_cert_url": os.environ["GOOGLE_CLIENT_X509_CERT_URL"],
            "universe_domain": "googleapis.com",
        })

        self.save_hyperparameters(ignore=['credentials', 'client'])
        self.client = vision.ImageAnnotatorClient(credentials=credentials)

    def detect_text(self, image: torch.Tensor) -> str:
        """Run Google Vision OCR on a single image tensor (C, H, W) in [0, 1] range."""
        image = (image * 255).clip(0, 255).to(torch.uint8)
        image_np = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
        pil_image = Image.fromarray(image_np)
        with io.BytesIO() as buffer:
            pil_image.save(buffer, format="PNG")
            content = buffer.getvalue()

        vision_image = vision.Image(content=content)
        image_context = vision.ImageContext(language_hints=['uk'])
        response = self.client.text_detection(image=vision_image, image_context=image_context)
        return response.full_text_annotation.text

    def test_step(self, batch: TestLystBatch, batch_idx: int) -> None:
        images, targets = batch
        predictions = [self.detect_text(img) for img in images]
        self._log_predictions_batch(predictions, list(targets))
        self.log("test/cer", self.cer_metric, on_step=False, on_epoch=True, prog_bar=True)
