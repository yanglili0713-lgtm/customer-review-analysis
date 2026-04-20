from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ID2LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with Qwen LoRA sentiment adapter.")
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=str(PROJECT_ROOT / "experiments" / "qwen_lora_sentiment" / "outputs" / "adapter"),
    )
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    adapter_dir = Path(args.adapter_dir)

    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    peft_config = PeftConfig.from_pretrained(adapter_dir)
    base_model_name = peft_config.base_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=3,
        trust_remote_code=True,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    model = PeftModel.from_pretrained(base_model, adapter_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    encoded = tokenizer(
        [args.text],
        truncation=True,
        padding=True,
        max_length=args.max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

    pred_id = int(probs.argmax())
    result = {
        "text": args.text,
        "pred_id": pred_id,
        "pred_label": ID2LABEL[pred_id],
        "prob_negative": float(probs[0]),
        "prob_neutral": float(probs[1]),
        "prob_positive": float(probs[2]),
        "pred_confidence": float(probs.max()),
        "base_model_name": base_model_name,
        "adapter_dir": str(adapter_dir),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()