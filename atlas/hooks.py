from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.device import resolve_device, resolve_dtype
from utils.logging import get_logger

LOGGER = get_logger("atlas.hooks")

@dataclass
class AttentionTrace:
    input_ids: torch.LongTensor
    tokens: List[str]
    decision_position: int
    attentions: torch.FloatTensor   # (L, H, T)
    logits_at_decision: torch.FloatTensor


def _is_lora_dir(path: str) -> bool:
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "adapter_config.json"))

def _read_adapter_base(adapter_path: str) -> Optional[str]:
    cfg = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.exists(cfg):
        return None
    with open(cfg, "r", encoding="utf-8") as f:
        return json.load(f).get("base_model_name_or_path")

def load_model_and_tokenizer(
    model_name_or_path: str,
    device: Optional[str] = None,
    dtype: str = "auto",
    adapter_path: Optional[str] = None,
    base_model_name_or_path: Optional[str] = None,
    trust_remote_code: bool = True,
) -> Tuple[torch.nn.Module, "AutoTokenizer"]:
    resolved_device = resolve_device(device)
    resolved_dtype = resolve_dtype(dtype, resolved_device)

    if adapter_path is None and _is_lora_dir(model_name_or_path):
        adapter_path = model_name_or_path
        model_name_or_path = base_model_name_or_path or _read_adapter_base(adapter_path)
        if not model_name_or_path:
            raise ValueError(
                f"{adapter_path} looks like a LoRA adapter but no base model is set. "
                "Pass base_model_name_or_path explicitly."
            )

    tok_source = adapter_path or model_name_or_path
    LOGGER.info("Loading tokenizer from %s", tok_source)
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    LOGGER.info("Loading base model %s (dtype=%s, device=%s)",
                model_name_or_path, resolved_dtype, resolved_device)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=resolved_dtype,
        attn_implementation="eager",
        trust_remote_code=trust_remote_code,
    )

    if adapter_path is not None:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError("LoRA support requires 'peft'. Install: pip install peft") from exc
        LOGGER.info("Attaching LoRA adapter %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        try:
            model = model.merge_and_unload()
            LOGGER.info("LoRA merged into base weights.")
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("merge_and_unload failed (%s); running with PEFT wrapper.", exc)

    model.to(resolved_device)
    model.eval()
    return model, tokenizer


def _slice_decision_attentions(
    attentions, decision_position: int, seq_len: int,
) -> torch.FloatTensor:
    layers = []
    for layer_attn in attentions:
        # layer_attn: (1, H, T, T)
        layers.append(layer_attn[0, :, decision_position, :seq_len].detach().float().cpu())
    return torch.stack(layers, dim=0)  # (L, H, seq_len)


def run_with_attentions(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_length: int = 1024,
) -> AttentionTrace:
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                    max_length=max_length, padding=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attention_mask,
                    output_attentions=True, use_cache=False)

    seq_len = int(attention_mask.sum().item()) if attention_mask is not None else int(input_ids.shape[-1])
    decision_position = seq_len - 1
    attn = _slice_decision_attentions(out.attentions, decision_position, seq_len)
    logits = out.logits[0, decision_position, :].detach().float().cpu()
    input_ids_cpu = input_ids[0, :seq_len].detach().cpu()
    tokens = tokenizer.convert_ids_to_tokens(input_ids_cpu.tolist())

    return AttentionTrace(
        input_ids=input_ids_cpu,
        tokens=tokens,
        decision_position=decision_position,
        attentions=attn,
        logits_at_decision=logits,
    )
