"""DPO with a new LoRA adapter on the merged SFT model; the reference is the SFT model itself
(adapter disabled), so only one model is held in memory.

    python -m redactor.train.dpo --model runs/sft-4b-merged --pairs runs/dpo_pairs.jsonl \
        --out runs/dpo-4b
"""

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", default="runs/dpo_pairs.jsonl")
    ap.add_argument("--out", default="runs/dpo-4b")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--loss", default="sigmoid", help="comma-separated, e.g. sigmoid,sft (RPO)")
    ap.add_argument("--weights", default="", help="comma-separated weights for --loss")
    a = ap.parse_args()

    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    ds = load_dataset("json", data_files=a.pairs, split="train").train_test_split(
        test_size=0.05, seed=0)
    tok = AutoTokenizer.from_pretrained(a.model)
    cfg = DPOConfig(
        output_dir=a.out, beta=a.beta, loss_type=a.loss.split(","),
        loss_weights=[float(w) for w in a.weights.split(",")] if a.weights else None,
        num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=5e-6, lr_scheduler_type="cosine",
        warmup_steps=0.05, bf16=True, max_length=2048, gradient_checkpointing=True,
        logging_steps=10, eval_strategy="steps", eval_steps=100, save_strategy="no",
        report_to=[], seed=0, model_init_kwargs={"dtype": "bfloat16"})
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=a.model, args=cfg, train_dataset=ds["train"],
                         eval_dataset=ds["test"], processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(f"{a.out}/final")


if __name__ == "__main__":
    main()
