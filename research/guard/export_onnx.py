"""Turn a trained model into what the Docker image needs: model.onnx, tokenizer.json, guard_version.txt. Needs torch and onnx.

    python research/guard/export_onnx.py ~/slmesh-work/guard-model-2/merged ~/slmesh-work/guard-model-2/onnx [--int8]

--int8 also shrinks the weights to 8 bits; check the test scores afterwards, because it can cost accuracy.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification

    src, out = Path(a.model).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(src, local_files_only=True, dtype=torch.float32,
                                                               attn_implementation="eager").eval()

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    ids = torch.ones((1, 16), dtype=torch.long)
    full = out / ("model-fp32.onnx" if a.int8 else "model.onnx")
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(Logits(), (ids, torch.ones_like(ids)), str(full), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(full), str(out / "model.onnx"), weight_type=QuantType.QInt8)
        full.unlink()
    for name in ("tokenizer.json", "guard_version.txt"):
        shutil.copy(src / name, out / name)
    print(f"{out}: model.onnx {(out / 'model.onnx').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
