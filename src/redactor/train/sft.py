"""LoRA supervised fine-tuning of a small instruction model to list personal data as JSON.

    python -m redactor.train.sft --model Qwen/Qwen3-1.7B --out runs/sft-1.7b
"""

import argparse
import json

from redactor.train.corpus import training_chunks
from redactor.train.data import sft_examples

MAX_WORDS = 350


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    a = ap.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    examples = sft_examples(training_chunks(MAX_WORDS), max_empty_share=0.2, seed=0)
    ds = Dataset.from_list(examples).train_test_split(test_size=0.02, seed=0)
    tok = AutoTokenizer.from_pretrained(a.model)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_ratio=0.03, bf16=True, max_length=2048, assistant_only_loss=False,
        completion_only_loss=None, gradient_checkpointing=True, logging_steps=50,
        eval_strategy="steps", eval_steps=500, save_strategy="steps", save_steps=500,
        save_total_limit=2, report_to=[], seed=0,
        model_init_kwargs={"torch_dtype": "bfloat16"},
        chat_template_kwargs={"enable_thinking": False})
    trainer = SFTTrainer(model=a.model, args=cfg, train_dataset=ds["train"],
                         eval_dataset=ds["test"], processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(f"{a.out}/final")
    with open(f"{a.out}/final/train_info.json", "w") as f:
        json.dump({"base_model": a.model, "examples": len(ds["train"])}, f)


if __name__ == "__main__":
    main()
