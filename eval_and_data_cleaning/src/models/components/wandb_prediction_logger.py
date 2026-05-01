from lightning import LightningModule
from torchmetrics.text import CharErrorRate


class WandbPredictionLoggerMixin(LightningModule):
    """Mixin that buffers (prediction, ground_truth) pairs during test steps
    and logs them as a wandb.Table at the end of the test epoch.

    Subclasses must call super().__init__() and use self._log_prediction()
    in their test_step to register each sample.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cer_metric = CharErrorRate()
        self._prediction_rows: list[tuple[str, str]] = []

    def _log_prediction(self, prediction: str, ground_truth: str) -> None:
        """Buffer a single prediction/ground_truth pair."""
        self._prediction_rows.append((prediction, ground_truth))

    def _log_predictions_batch(self, predictions: list[str], targets: list[str]) -> None:
        """Buffer a batch of prediction/ground_truth pairs and update CER."""
        self.cer_metric.update(preds=predictions, target=targets)
        self._prediction_rows.extend(zip(predictions, targets))

    def on_test_epoch_end(self) -> None:
        """Log final CER scalar and a prediction table to wandb (if available)."""
        cer = self.cer_metric.compute()
        self.log("test/cer", cer, on_epoch=True, prog_bar=True)
        print(f"\nFinal CER: {cer:.4f}\n")

        for logger in self.loggers:
            if hasattr(logger, "experiment") and hasattr(logger.experiment, "log"):
                import wandb

                table = wandb.Table(columns=["prediction", "ground_truth"])
                for pred, gt in self._prediction_rows:
                    table.add_data(pred, gt)
                logger.experiment.log({"test/predictions": table})
                break

        self._prediction_rows.clear()
