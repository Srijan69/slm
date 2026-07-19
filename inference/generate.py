"""
inference/generate.py
---------------------
Text generation with KV-Cache for efficient autoregressive decoding.

Sampling strategies:
  - Greedy   : always pick the highest-probability next token (deterministic)
  - Top-k    : sample from the k most likely tokens
  - Top-p    : nucleus sampling — sample from the smallest set of tokens
               whose cumulative probability exceeds p
  - Temperature: scale logits before softmax to control "randomness"

Usage:
  python -m inference.generate --prompt "Once upon a time" --max-new-tokens 100
"""

import torch
import torch.nn.functional as F
from typing import List, Optional

from model.transformer import SLM
from model.config import ModelConfig


@torch.no_grad()
def generate(
    model: SLM,
    prompt_ids: List[int],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    eos_id: Optional[int] = None,
    device: torch.device = None,
) -> List[int]:
    """
    Autoregressively generate tokens given a prompt.

    Args:
        model         : trained SLM
        prompt_ids    : tokenized prompt (list of ints)
        max_new_tokens: how many new tokens to generate
        temperature   : > 1 = more random, < 1 = more focused, 1 = unchanged
        top_k         : keep only top-k logits before sampling (0 = disabled)
        top_p         : nucleus sampling cutoff (1.0 = disabled)
        eos_id        : stop generation when this token is produced
        device        : torch device

    Returns:
        Full list of token IDs (prompt + generated)
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    tokens = list(prompt_ids)

    # Initial forward pass: prefill the KV-cache with the prompt
    x = torch.tensor([tokens], dtype=torch.long, device=device)  # (1, prompt_len)
    _, kv_caches = model(x)

    for _ in range(max_new_tokens):
        # Feed ONLY the last token (KV-cache holds the rest)
        last = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)

        logits, kv_caches = model(last, kv_caches=kv_caches)
        logits = logits[0, -1, :]   # (vocab_size,) — last position

        # ── Temperature scaling ────────────────────────────────
        if temperature != 1.0:
            logits = logits / temperature

        # ── Top-k filtering ────────────────────────────────────
        if top_k > 0:
            top_k_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < top_k_vals[-1], float("-inf"))

        # ── Top-p (nucleus) filtering ──────────────────────────
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            # Remove tokens where cumulative prob already exceeds top_p
            sorted_remove = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits[sorted_remove] = float("-inf")
            logits = torch.zeros_like(logits).scatter_(0, sorted_idx, sorted_logits)

        # ── Sample ─────────────────────────────────────────────
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()

        tokens.append(next_token)

        if eos_id is not None and next_token == eos_id:
            break

    return tokens


# ── CLI entry-point ───────────────────────────────────────────
if __name__ == "__main__":
    import argparse, sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from model.config import SLMConfig
    from tokenizer.bpe import BPETokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,  help="Path to .pt checkpoint")
    parser.add_argument("--tokenizer",  required=True,  help="Path to tokenizer JSON")
    parser.add_argument("--prompt",     default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature",    type=float, default=0.8)
    parser.add_argument("--top-k",          type=int,   default=50)
    parser.add_argument("--top-p",          type=float, default=0.9)
    args = parser.parse_args()

    # Load tokenizer
    tok = BPETokenizer.load(args.tokenizer)

    # Load model
    cfg = ModelConfig()
    model = SLM(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Generate
    prompt_ids = [tok.bos_id] + tok.encode(args.prompt)
    output_ids = generate(
        model, prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_id=tok.eos_id,
    )

    # Decode and print
    output_text = tok.decode(output_ids[len(prompt_ids):])
    print(f"\nPrompt : {args.prompt}")
    print(f"Output : {output_text}")
