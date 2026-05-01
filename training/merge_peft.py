import argparse
from peft import PeftModel
from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer
import torch
import json
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_checkpoint", type=str, required=True, help="Path to the LoRA checkpoint")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save the merged model")
    args = parser.parse_args()

    adapter_config_path = os.path.join(args.lora_checkpoint, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        raise ValueError(f"Could not find adapter_config.json in {args.lora_checkpoint}")
        
    with open(adapter_config_path, "r") as f:
        adapter_config = json.load(f)
        
    base_model_id = adapter_config.get("base_model_name_or_path")
    if not base_model_id:
        raise ValueError("adapter_config.json does not contain 'base_model_name_or_path'")
        
    print(f"Detected base model: {base_model_id}")

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
        )
    except Exception as e:
        print(f"Failed to load AutoModelForCausalLM: {e}, falling back to AutoModel")
        base_model = AutoModel.from_pretrained(
            base_model_id, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
        )
        
    try:
        processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
        print("Loaded AutoProcessor")
    except Exception as e:
        processor = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        print("Loaded AutoTokenizer")

    print("Loaded base model")
    model = PeftModel.from_pretrained(base_model, args.lora_checkpoint, dtype=torch.bfloat16)
    print("Made peft model")
    merged = model.merge_and_unload()
    print("Merged peft model")
    
    # Save the processor structure to properly transfer generation and vision configs
    processor.save_pretrained(args.output_dir)
    merged.save_pretrained(args.output_dir)

    print(f"Successfully saved merged model and config/processor files to: {args.output_dir}")
