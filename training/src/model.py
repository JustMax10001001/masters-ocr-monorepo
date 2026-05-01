from __future__ import annotations

import logging
import os
from pathlib import Path

from omegaconf import DictConfig
from transformers import AutoModel

log = logging.getLogger(__name__)


def ensure_model_snapshot(cfg: DictConfig) -> None:
    """Download the model snapshot from HuggingFace if *local_dir* is missing."""
    local_dir = Path(cfg.model.local_dir)
    if not local_dir.exists():
        log.info(
            "Local model snapshot not found at '%s'. Downloading from '%s'…",
            local_dir,
            cfg.model.hf_repo,
        )
        from huggingface_hub import snapshot_download

        snapshot_download(cfg.model.hf_repo, local_dir=str(local_dir))
        log.info("Download complete: %s", local_dir)
    else:
        log.info("Using existing model snapshot at '%s'.", local_dir)


def load_model_and_tokenizer(cfg: DictConfig) -> tuple:
    """Load the model and tokenizer, via Unsloth or plain HF depending on config."""
    model_cfg = cfg.model
    use_unsloth: bool = cfg.get("use_unsloth", True)
    log.info("Loading model from '%s' (unsloth=%s) ...", model_cfg.local_dir, use_unsloth)

    if use_unsloth:
        from unsloth import FastVisionModel

        os.environ["UNSLOTH_WARN_UNINITIALIZED"] = "0"
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=model_cfg.local_dir,
            load_in_4bit=model_cfg.load_in_4bit,
            auto_model=AutoModel,
            trust_remote_code=model_cfg.trust_remote_code,
            unsloth_force_compile=model_cfg.unsloth_force_compile,
            use_gradient_checkpointing=model_cfg.use_gradient_checkpointing,
            device_map="cuda:0",
        )
    else:
        from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        import torch

        load_kwargs = {
            "trust_remote_code": model_cfg.trust_remote_code,
            "torch_dtype": torch.bfloat16,
        }
        
        if model_cfg.get("load_in_4bit", False):
            log.info("Enabling 4-bit quantization with BitsAndBytes")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = {"": 0}

        log.info("Attempting to load AutoModelForCausalLM and AutoProcessor...")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_cfg.local_dir,
                **load_kwargs
            )
        except Exception as e:
            log.warning("AutoModelForCausalLM failed (%s), falling back to AutoModel.", e)
            model = AutoModel.from_pretrained(
                model_cfg.local_dir,
                **load_kwargs
            )

        try:
            tokenizer = AutoProcessor.from_pretrained(
                model_cfg.local_dir,
                trust_remote_code=model_cfg.trust_remote_code,
            )
            log.info("Loaded AutoProcessor.")
        except Exception as e:
            log.warning("AutoProcessor failed (%s), falling back to AutoTokenizer.", e)
            tokenizer = AutoTokenizer.from_pretrained(
                model_cfg.local_dir,
                trust_remote_code=model_cfg.trust_remote_code,
            )
            log.info("Loaded AutoTokenizer.")

    log.info("Model and tokenizer loaded successfully.")
    return model, tokenizer


def apply_lora(model, cfg: DictConfig):
    use_unsloth: bool = cfg.get("use_unsloth", True)
    lora_cfg = cfg.lora
    target_modules = list(lora_cfg.target_modules)
    log.info(
        "Applying LoRA (r=%d, alpha=%d) to modules: %s",
        lora_cfg.r,
        lora_cfg.lora_alpha,
        target_modules,
    )

    if use_unsloth:
        from unsloth import FastVisionModel

        model = FastVisionModel.get_peft_model(
            model,
            target_modules=target_modules,
            r=lora_cfg.r,
            lora_alpha=lora_cfg.lora_alpha,
            lora_dropout=lora_cfg.lora_dropout,
            bias=lora_cfg.bias,
            random_state=lora_cfg.random_state,
            use_rslora=lora_cfg.use_rslora,
            loftq_config=lora_cfg.loftq_config,
        )
    else:
        from peft import LoraConfig, get_peft_model

        peft_config = LoraConfig(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.lora_alpha,
            lora_dropout=lora_cfg.lora_dropout,
            bias=lora_cfg.bias,
            target_modules=target_modules,
        )
        model = get_peft_model(model, peft_config)

    return model


def merge_and_save(lora_checkpoint: str, merge_dir: str) -> None:
    """Merge LoRA adapters into the base weights and save a vLLM-ready checkpoint.

    The resulting directory contains a standard HuggingFace model (float16)
    that can be loaded directly by vLLM::

        vllm serve <merge_dir> --trust-remote-code

    Parameters
    ----------
    lora_checkpoint:
        Directory containing the saved LoRA adapter and configurations.
    merge_dir:
        Directory where the merged model will be written.
    """
    import gc
    import torch
    import json
    import os
    from peft import PeftModel
    from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    gc.collect()
    torch.cuda.empty_cache()

    log.info("Merging LoRA adapters from '%s' into base weights → '%s' …", lora_checkpoint, merge_dir)
    
    adapter_config_path = os.path.join(lora_checkpoint, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        log.error("Could not find adapter_config.json in %s", lora_checkpoint)
        return
        
    with open(adapter_config_path, "r") as f:
        adapter_config = json.load(f)
        
    base_model_id = adapter_config.get("base_model_name_or_path")
    if not base_model_id:
        log.error("adapter_config.json does not contain 'base_model_name_or_path'")
        return

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
        )
    except Exception as e:
        log.warning("Failed to load AutoModelForCausalLM: %s, falling back to AutoModel", e)
        base_model = AutoModel.from_pretrained(
            base_model_id, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
        )
        
    try:
        processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    except Exception:
        processor = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)

    log.info("Loading PEFT adapters and merging...")
    model = PeftModel.from_pretrained(base_model, lora_checkpoint, torch_dtype=torch.bfloat16)
    merged = model.merge_and_unload()

    log.info("Saving merged model to '%s' …", merge_dir)
    processor.save_pretrained(merge_dir)
    merged.save_pretrained(merge_dir, safe_serialization=True)
    log.info("Merged model saved. Ready for: vllm serve %s --trust-remote-code", merge_dir)
