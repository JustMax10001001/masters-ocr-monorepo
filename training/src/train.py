from __future__ import annotations
import evaluate
from accelerate.accelerator import Accelerator

import logging
from trl import SFTTrainer, SFTConfig

from typing import Callable
import numpy as np

import torch
from omegaconf import DictConfig
from transformers import Trainer, TrainingArguments, EvalPrediction

from datasets import Dataset

from src.collator import DeepSeekOCR2DataCollator
from src.model import merge_and_save

log = logging.getLogger(__name__)
class CERMetricComputer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        from evaluate import load
        self.cer_metric = load("cer")
        self.first_eval = True
        self.eval_table_data = []
        self.current_prefix = "eval"

    def __call__(self, r: EvalPrediction, compute_result: bool = False) -> dict | None:
        from accelerate.utils import gather_object
        from accelerate.state import PartialState
        state = PartialState()
        
        if r is not None and r.predictions is not None:
            logits = r.predictions[0] if isinstance(r.predictions, tuple) else r.predictions
            labels = r.label_ids

            shift_logits = logits[..., :-1, :]
            shift_labels = labels[..., 1:]

            pred_ids = torch.argmax(shift_logits, axis=-1)
            pad_token = getattr(self.tokenizer, "pad_token_id", None) or 0
            
            pred_ids = torch.where(shift_labels != -100, pred_ids, pad_token)
            labels_aligned = torch.where(shift_labels != -100, shift_labels, pad_token)

            pred_str = self.tokenizer.batch_decode(pred_ids.detach().cpu().numpy(), skip_special_tokens=True)
            label_str = self.tokenizer.batch_decode(labels_aligned.detach().cpu().numpy(), skip_special_tokens=True)

            if self.first_eval:
                log.info("First evaluation. Printing some examples...")
                for i in range(min(5, len(pred_str))):
                    log.info("Label:\n==========\n%s\n==========", label_str[i])
                    log.info("Prediction:\n==========\n%s\n==========", pred_str[i])
                self.first_eval = False

            self.cer_metric.add_batch(predictions=pred_str, references=label_str)
            
            gathered_preds = gather_object(pred_str)
            gathered_labels = gather_object(label_str)
            
            if state.is_main_process:
                self.eval_table_data.extend(zip(gathered_preds, gathered_labels))

        if compute_result:
            self.first_eval = True
            import wandb
            
            if state.is_main_process and wandb.run is not None:
                table = wandb.Table(columns=["Prediction", "Label"], data=self.eval_table_data)
                wandb.log({f"{self.current_prefix}_predictions": table}, commit=False)
                
            self.eval_table_data.clear()
            return {"cer": self.cer_metric.compute()}
            
        return None

class OCRTrainer(SFTTrainer):
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        self.compute_metrics.current_prefix = metric_key_prefix
        return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

def build_trainer(
    model,
    tokenizer,
    train_dataset: Dataset,
    validation_dataset: Dataset | dict[str, Dataset] | None,
    cfg: DictConfig,
) -> Trainer:
    use_unsloth: bool = cfg.get("use_unsloth", True)
    if use_unsloth:
        from unsloth import FastVisionModel, is_bf16_supported

        FastVisionModel.for_training(model)
        _is_bf16 = is_bf16_supported()
    else:
        _is_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    training_cfg = cfg.training
    collator_type = cfg.model.get("collator_type", "deepseek_ocr2")
    log.info("Using data collator: %s", collator_type)
    
    if collator_type == "deepseek_ocr2":
        data_collator = DeepSeekOCR2DataCollator(
            tokenizer=tokenizer,
            model=model,
            image_size=training_cfg.image_size,
            base_size=training_cfg.base_size,
            crop_mode=training_cfg.crop_mode,
            train_on_responses_only=training_cfg.train_on_responses_only,
            max_length=cfg.model.get("max_length", 2048),
        )
    elif collator_type == "hf_processor":
        from src.collator import HFProcessorDataCollator
        data_collator = HFProcessorDataCollator(
            processor=tokenizer,
            train_on_responses_only=training_cfg.train_on_responses_only,
            max_length=cfg.model.get("max_length", 2048),
        )
    else:
        from transformers import DataCollatorForSeq2Seq
        log.warning("Falling back to standard DataCollatorForSeq2Seq. Images might not be processed correctly.")
        data_collator = DataCollatorForSeq2Seq(tokenizer)

    training_kwargs: dict = dict(
        per_device_eval_batch_size=training_cfg.get("per_device_eval_batch_size"),
        batch_eval_metrics=True,
        per_device_train_batch_size=training_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=training_cfg.gradient_accumulation_steps,
        warmup_ratio=training_cfg.warmup_ratio,
        learning_rate=training_cfg.learning_rate,
        logging_steps=training_cfg.logging_steps,
        optim=training_cfg.optim,
        weight_decay=training_cfg.weight_decay,
        lr_scheduler_type=training_cfg.lr_scheduler_type,
        seed=training_cfg.seed,
        fp16=not _is_bf16,
        bf16=_is_bf16,
        output_dir=training_cfg.output_dir,
        report_to=training_cfg.report_to,
        dataloader_num_workers=training_cfg.dataloader_num_workers,
        dataset_num_proc=training_cfg.dataloader_num_workers,
        remove_unused_columns=training_cfg.remove_unused_columns,
        gradient_checkpointing=training_cfg.gradient_checkpointing,
        run_name=training_cfg.run_name + "_" + training_cfg.run_name_suffix,
    )

    if training_cfg.get("max_steps") is not None:
        training_kwargs["max_steps"] = training_cfg.max_steps
    if training_cfg.get("num_train_epochs") is not None:
        training_kwargs["num_train_epochs"] = training_cfg.num_train_epochs

    args = SFTConfig(
        eval_strategy=training_cfg.eval_strategy,
        eval_steps=training_cfg.eval_steps,
        use_liger_kernel=training_cfg.use_liger_kernel,
        max_length=cfg.model.get("max_length", 2048),
        **training_kwargs,
    )

    # train_dataset = ConcatDataset(train_datasets)
    # if validation_datasets:
    #     validation_dataset = ConcatDataset(validation_datasets)
    # else:
    #     validation_dataset = None

    trainer = OCRTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=CERMetricComputer(tokenizer),
        args=args,
    )
    return trainer


def run_training(
    trainer: Trainer, cfg: DictConfig, accelerator: Accelerator | None
) -> None:
    if torch.cuda.is_available():
        gpu_stats = torch.cuda.get_device_properties(0)
        start_mem = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
        max_mem = round(gpu_stats.total_memory / 1024**3, 3)
        log.info("GPU: %s  |  max memory: %.3f GB  |  reserved: %.3f GB",
                 gpu_stats.name, max_mem, start_mem)
    
    if cfg.training.eval_on_start:
        log.info("Checking evaluation loop...")
        trainer.evaluate()
    else:
        log.info("Skipping initial evaluation.")

    log.info("Starting training...")
    trainer_stats = trainer.train()
    log.info(
        "Training complete in %.1f seconds.", trainer_stats.metrics["train_runtime"]
    )

    if torch.cuda.is_available():
        used_mem = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
        log.info(
            "Peak GPU memory: %.3f GB (%.1f %% of total).",
            used_mem,
            used_mem / max_mem * 100,
        )

    save_dir: str = cfg.training.save_dir
    log.info("Saving model parameters to '%s'...", save_dir)
    trainer.model.save_pretrained(save_dir)
    trainer.processing_class.save_pretrained(save_dir)
    log.info("Saved.")

    merge_dir: str | None = cfg.training.get("merge_dir")
    if merge_dir and cfg.model.lora:
        if accelerator is None or accelerator.is_main_process:
            merge_and_save(save_dir, merge_dir)
        if accelerator is not None:
            # Prevent background worker completion until the main process successfully writes out the final merge 
            accelerator.wait_for_everyone()
