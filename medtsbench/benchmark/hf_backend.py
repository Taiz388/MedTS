from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class MockBackend:
    def __init__(self, model_name: str = "mock") -> None:
        self.model_name = model_name

    def generate_chat(self, messages: list[dict[str, str]], **_: Any) -> str:
        last = messages[-1]["content"].lower() if messages else ""
        if "case_header" in last:
            return '{"tool":"get_labs","args":{"variable":["creatinine","lactate","wbc"],"start_hour":0}}'
        if "submit" in last or "step limit" in last or "observation" in last:
            return '{"tool":"submit_answer","args":{"prediction":"no","risk_score":0.25,"risk_level":"low","evidence":[],"reasoning":"Mock backend placeholder.","next_check":[]}}'
        return '{"prediction":"no","risk_score":0.25,"risk_level":"low","evidence":[],"reasoning":"Mock backend placeholder.","next_check":[]}'

    def generate_chats(self, batch_messages: list[list[dict[str, str]]], **kwargs: Any) -> list[str]:
        return [self.generate_chat(messages, **kwargs) for messages in batch_messages]


class _ChatTemplateMixin:
    tokenizer: Any
    model_path: str

    def _is_qwen3(self) -> bool:
        return "qwen3" in self.model_path.lower() or "qwen" in self.model_path.lower()

    def _messages_to_text(self, messages: list[dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            # Qwen3 thinking mode is very slow and often consumes the whole answer budget.
            # Disable it with the tokenizer hard switch while keeping the full clinical context.
            if self._is_qwen3():
                kwargs["enable_thinking"] = False
            try:
                return self.tokenizer.apply_chat_template(messages, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                return self.tokenizer.apply_chat_template(messages, **kwargs)
        return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"


class LocalHFBackend(_ChatTemplateMixin):
    def __init__(
        self,
        model_path: str | Path,
        max_new_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float = 0.9,
        load_in_4bit: bool = False,
        trust_remote_code: bool = True,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Local HF inference requires torch and transformers. Install the benchmark inference extras before running real models."
            ) from exc
        self.torch = torch
        self.model_path = str(model_path)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=trust_remote_code,
            local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        kwargs: dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": "auto",
            "trust_remote_code": trust_remote_code,
            "local_files_only": True,
        }
        if load_in_4bit:
            kwargs["load_in_4bit"] = True
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
        self.model.eval()

    def _encode_texts(self, texts: list[str]):
        encoded = self.tokenizer(texts, return_tensors="pt", padding=True)
        return encoded.to(self.model.device) if hasattr(encoded, "to") else encoded

    def generate_chat(self, messages: list[dict[str, str]], **_: Any) -> str:
        return self.generate_chats([messages])[0]

    def generate_chats(self, batch_messages: list[list[dict[str, str]]], **_: Any) -> list[str]:
        if not batch_messages:
            return []
        texts = [self._messages_to_text(messages) for messages in batch_messages]
        encoded = self._encode_texts(texts)
        input_ids = encoded["input_ids"]
        generation_inputs = {"input_ids": input_ids}
        attention_mask = encoded.get("attention_mask") if isinstance(encoded, dict) else getattr(encoded, "attention_mask", None)
        if attention_mask is not None:
            generation_inputs["attention_mask"] = attention_mask
        do_sample = self.temperature > 0
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p
        with self.torch.inference_mode():
            output = self.model.generate(**generation_inputs, **gen_kwargs)
        start = input_ids.shape[-1]
        return [
            self.tokenizer.decode(output[i][start:], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            for i in range(output.shape[0])
        ]


class LocalVLLMBackend(_ChatTemplateMixin):
    def __init__(
        self,
        model_path: str | Path,
        max_new_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float = 0.9,
        trust_remote_code: bool = True,
    ) -> None:
        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError("vLLM backend requires vllm installed in the active environment.") from exc
        self.model_path = str(model_path)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=trust_remote_code,
            local_files_only=True,
        )
        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
        )
        max_model_len = int(os.environ.get("MEDTS_VLLM_MAX_MODEL_LEN", "12288"))
        gpu_memory_utilization = float(os.environ.get("MEDTS_VLLM_GPU_MEMORY_UTILIZATION", "0.90"))
        enforce_eager = os.environ.get("MEDTS_VLLM_ENFORCE_EAGER", "0").lower() in {"1", "true", "yes"}
        llm_kwargs = {
            "model": self.model_path,
            "trust_remote_code": trust_remote_code,
            "dtype": "auto",
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "enforce_eager": enforce_eager,
        }
        max_num_batched_tokens = os.environ.get("MEDTS_VLLM_MAX_NUM_BATCHED_TOKENS")
        if max_num_batched_tokens:
            llm_kwargs["max_num_batched_tokens"] = int(max_num_batched_tokens)
        self.llm = LLM(**llm_kwargs)

    def generate_chat(self, messages: list[dict[str, str]], **_: Any) -> str:
        return self.generate_chats([messages])[0]

    def generate_chats(self, batch_messages: list[list[dict[str, str]]], **_: Any) -> list[str]:
        if not batch_messages:
            return []
        texts = [self._messages_to_text(messages) for messages in batch_messages]
        outputs = self.llm.generate(texts, self.sampling_params, use_tqdm=False)
        return [out.outputs[0].text.strip() if out.outputs else "" for out in outputs]


def load_backend(
    backend: str,
    model_path: str | Path | None,
    model_name: str,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
    top_p: float = 0.9,
    load_in_4bit: bool = False,
):
    if backend == "mock":
        return MockBackend(model_name=model_name)
    if backend == "hf":
        if model_path is None:
            raise ValueError("HF backend requires model_path.")
        return LocalHFBackend(
            model_path=model_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            load_in_4bit=load_in_4bit,
        )
    if backend == "vllm":
        if model_path is None:
            raise ValueError("vLLM backend requires model_path.")
        return LocalVLLMBackend(
            model_path=model_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    raise ValueError(f"Unknown backend: {backend}")
