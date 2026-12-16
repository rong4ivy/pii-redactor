"""Merge a LoRA adapter into its base model (bf16), e.g. the SFT model before DPO.

    python -m redactor.train.merge --base Qwen/Qwen3-4B --adapter runs/sft-4b/final \
        --out runs/sft-4b-merged
"""

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    merged.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)


if __name__ == "__main__":
    main()
