"""Merge a peft LoRA adapter into its base model and save plain Hugging Face safetensors (for `ollama create`).
usage: python _peft_merge.py --model BASE --adapter DIR --save-path OUT [--dtype auto]"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from _peft_common import load_base


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--save-path", required=True)
    a.add_argument("--dtype", default="bfloat16")
    args = a.parse_args()
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    model = PeftModel.from_pretrained(load_base(args.model, dtype, "cpu"), args.adapter).merge_and_unload()
    model.save_pretrained(args.save_path, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.save_path)
    print(f"merged model saved to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
