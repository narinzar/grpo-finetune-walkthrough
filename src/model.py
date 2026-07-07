"""Model loading and sampling utilities.

Loads a policy model (trainable) and a frozen reference copy (for the KL
penalty). Provides a group-sampling helper that, for each prompt, draws G
completions with sampling enabled and returns the token ids, an attention mask,
and a completion mask that marks which tokens were generated (as opposed to
prompt or padding).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_models(
    model_name: str = DEFAULT_MODEL,
    device: str | None = None,
):
    """Load tokenizer, trainable policy, and frozen reference model.

    Returns (tokenizer, policy, reference, device). The reference model has
    ``requires_grad_(False)`` and is kept in eval mode.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = pick_device()

    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    reference = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

    policy.to(device)
    reference.to(device)

    reference.requires_grad_(False)
    reference.eval()

    return tokenizer, policy, reference, device


def format_chat_prompt(tokenizer, user_content: str) -> str:
    """Wrap a user prompt with the model's chat template."""
    messages = [{"role": "user", "content": user_content}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@dataclass
class GroupSample:
    sequences: torch.Tensor        # (batch, seq_len) full prompt+completion ids
    attention_mask: torch.Tensor   # (batch, seq_len) 1 for real tokens
    completion_mask: torch.Tensor  # (batch, seq_len) 1 for generated tokens
    prompt_len: int                # shared prompt length after left-padding
    completions_text: list[str]    # decoded generated text per sequence


@torch.no_grad()
def sample_group(
    tokenizer,
    policy,
    prompt_text: str,
    group_size: int,
    device: str,
    max_new_tokens: int = 200,
    temperature: float = 0.9,
    top_p: float = 0.95,
) -> GroupSample:
    """Sample ``group_size`` completions for a single prompt.

    Uses ``num_return_sequences`` so all G completions share one forward-batched
    generate call. Returns full sequences plus a mask over generated tokens.
    """
    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = enc["input_ids"].shape[1]

    out = policy.generate(
        **enc,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        num_return_sequences=group_size,
        pad_token_id=tokenizer.pad_token_id,
    )
    # out: (group_size, prompt_len + gen_len)
    sequences = out
    attention_mask = (sequences != tokenizer.pad_token_id).long()
    # Prompt tokens are identical across the group; mark generated region.
    completion_mask = torch.zeros_like(sequences)
    completion_mask[:, prompt_len:] = 1
    # Do not count padding inside the completion region.
    completion_mask = completion_mask * attention_mask

    completions_text = tokenizer.batch_decode(
        sequences[:, prompt_len:], skip_special_tokens=True
    )

    return GroupSample(
        sequences=sequences,
        attention_mask=attention_mask,
        completion_mask=completion_mask,
        prompt_len=prompt_len,
        completions_text=completions_text,
    )


def token_log_probs(model, sequences: torch.Tensor, attention_mask: torch.Tensor):
    """Forward pass returning per-token log-probs of the realized tokens.

    Returns (batch, seq_len - 1). Uses the shared helper from grpo.py.
    """
    from .grpo import masked_token_log_probs

    out = model(input_ids=sequences, attention_mask=attention_mask)
    return masked_token_log_probs(out.logits, sequences)
