"""Predictor for the fine-tuned LLM: vLLM with the LoRA adapter, greedy decoding."""

from redactor.format import SYSTEM_PROMPT, locate
from redactor.schema import Doc, Span


class LlmPredictor:
    max_words = 350

    def __init__(self, base_model: str, adapter: str | None, max_tokens: int = 2048):
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.llm = LLM(model=base_model, enable_lora=adapter is not None, max_lora_rank=16,
                       max_model_len=4096, gpu_memory_utilization=0.85)
        self.lora = LoRARequest("redactor", 1, adapter) if adapter else None
        self.params = SamplingParams(temperature=0, max_tokens=max_tokens)
        self.dropped = 0

    def predict(self, docs: list[Doc]) -> list[list[Span]]:
        chats = [[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": d.text}] for d in docs]
        outs = self.llm.chat(chats, self.params, lora_request=self.lora,
                             chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        result = []
        self.truncated = getattr(self, "truncated", 0) + sum(
            o.outputs[0].finish_reason == "length" for o in outs)
        for d, o in zip(docs, outs, strict=True):
            spans, dropped = locate(o.outputs[0].text, d.text)
            self.dropped += dropped
            result.append(spans)
        return result
