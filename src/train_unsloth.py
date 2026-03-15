#!/usr/bin/env python3
"""
Unsloth QLoRA Training Script
Uses Unsloth for optimized QLoRA training (2x faster, 60% less memory).
"""

import os
import sys
import gc
import time
import glob
import argparse
import torch
from datasets import load_dataset
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description="Train LoRA adapter using Unsloth")
    parser.add_argument("--model-name", required=True, help="Base model name")
    parser.add_argument("--data-dir", required=True, help="Directory with JSONL training data")
    parser.add_argument("--output-dir", required=True, help="Output directory for adapter")
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--job-id", default="", help="Job ID for logging")

    args = parser.parse_args()

    print(f"{'='*50}")
    print(f"Unsloth QLoRA Training")
    print(f"Model: {args.model_name}")
    print(f"Data: {args.data_dir}")
    print(f"Epochs: {args.num_epochs}, Batch: {args.batch_size}")
    print(f"LoRA r={args.lora_r}, alpha={args.lora_alpha}")
    print(f"{'='*50}")

    # Find JSONL files
    jsonl_files = sorted(glob.glob(os.path.join(args.data_dir, "*.jsonl")))
    if not jsonl_files:
        print(f"ERROR: No JSONL files found in {args.data_dir}")
        sys.exit(1)
    print(f"Found {len(jsonl_files)} JSONL file(s)")

    # Import Unsloth
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print("ERROR: Unsloth not installed. Falling back to standard transformers.")
        # Fallback to standard training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        USE_UNSLOTH = False
    else:
        USE_UNSLOTH = True

    if USE_UNSLOTH:
        # Load model with Unsloth (handles 4-bit quantization automatically)
        print(f"Loading model with Unsloth: {args.model_name}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_name,
            max_seq_length=args.max_seq_length,
            dtype=None,  # Auto-detect
            load_in_4bit=True,
        )

        # Apply LoRA with Unsloth
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            use_gradient_checkpointing="unsloth",
            max_seq_length=args.max_seq_length,
        )
    else:
        # Standard transformers fallback
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
        model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.enable_input_require_grads()

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.print_trainable_parameters()

    # Load dataset
    print(f"Loading dataset from {len(jsonl_files)} file(s)...")
    dataset = load_dataset("json", data_files=jsonl_files)

    def format_example(example):
        if "messages" in example:
            messages = example["messages"]
        elif "user" in example and "assistant" in example:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": example["user"]},
                {"role": "assistant", "content": f"<think>\n{example.get('think', '')}\n</think>\n{example['assistant']}"},
            ]
        else:
            messages = [
                {"role": "system", "content": example.get("instruction", "")},
                {"role": "user", "content": example.get("input", "")},
                {"role": "assistant", "content": example.get("output", "")},
            ]

        text = ""
        for msg in messages:
            text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"

        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=args.max_seq_length,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    dataset = dataset.map(format_example, remove_columns=dataset["train"].column_names)

    gc.collect()
    torch.cuda.empty_cache()

    # Training
    from transformers import TrainingArguments, Trainer

    os.makedirs(args.output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        save_strategy="epoch",
        bf16=True,
        fp16=False,
        logging_steps=1,
        dataloader_pin_memory=False,
        report_to="none",
        no_cuda=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        tokenizer=tokenizer,
    )

    print(f"\nStarting training ({args.num_epochs} epochs)...")
    start_time = time.time()
    trainer.train()
    duration = time.time() - start_time

    # Save adapter
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    hours = int(duration // 3600)
    minutes = int((duration % 3600) // 60)
    seconds = int(duration % 60)

    print(f"\n{'='*50}")
    print(f"Training complete! Adapter saved to: {args.output_dir}")
    print(f"Training time: {hours}h {minutes}m {seconds}s ({duration:.1f}s)")
    print(f"{'='*50}")

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
