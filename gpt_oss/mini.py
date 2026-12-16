"""Train and run a CPU-friendly mini gpt-oss MoE model on a laptop.

Usage:
    python -m gpt_oss.mini train --steps 200 --out mini_runs/default
    python -m gpt_oss.mini generate --checkpoint mini_runs/default --prompt "What is gpt-oss?" --chat
    python -m gpt_oss.mini chat --checkpoint mini_runs/default
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from gpt_oss.torch.model import ModelConfig, TokenGenerator, Transformer
from gpt_oss.torch.utils import init_distributed

BOS_TOKEN = 256
EOS_TOKEN = 257
USER_TOKEN = 258
ASSISTANT_TOKEN = 259

SPECIAL_TOKENS = {
    "<|bos|>": BOS_TOKEN,
    "<|eos|>": EOS_TOKEN,
    "<|user|>": USER_TOKEN,
    "<|assistant|>": ASSISTANT_TOKEN,
}

DEFAULT_DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "coding_dataset.txt"
_SPECIAL_PATTERN = re.compile("(" + "|".join(re.escape(k) for k in SPECIAL_TOKENS) + ")")

DEFAULT_CORPUS = "\n".join(
    [
        "<|user|>Who built you?<|assistant|>I am a mini gpt-oss Mixture-of-Experts model trained locally on a laptop CPU.<|eos|>",
        "<|user|>What architecture do you use?<|assistant|>I use RMSNorm, RoPE rotary embeddings, sliding-window grouped-query attention, SwiGLU, and top-k Mixture-of-Experts layers.<|eos|>",
        "<|user|>How does Mixture of Experts work?<|assistant|>A router gate selects the top-k experts per token so only active experts compute each forward pass.<|eos|>",
        "<|user|>Can I train you on my own text?<|assistant|>Yes. Pass --data path/to/your_text.txt to python -m gpt_oss.mini train to train on custom data.<|eos|>",
        "<|user|>Where is the model code defined?<|assistant|>The Transformer, AttentionBlock, and MLPBlock live in gpt_oss/torch/model.py.<|eos|>",
        "<|user|>How do I run inference?<|assistant|>Use python -m gpt_oss.mini generate or python -m gpt_oss.mini chat with a saved checkpoint folder.<|eos|>",
        "<|user|>Hello!<|assistant|>Hello! Ask me about the mini gpt-oss model, training, or your custom dataset.<|eos|>",
        "<|user|>What is 2 + 2?<|assistant|>2 + 2 equals 4.<|eos|>",
        "<|user|>What is Python?<|assistant|>Python is a high-level programming language widely used for machine learning and automation.<|eos|>",
        "<|user|>How do I save changes to Git?<|assistant|>Update your remote with git remote set-url origin <url>, then commit and push your branch.<|eos|>",
    ]
    * 25
)


class ByteTokenizer:
    """Compact UTF-8 byte-level tokenizer with special chat tokens (vocab size 260)."""

    vocab_size = 260
    bos_token = BOS_TOKEN
    eot_token = EOS_TOKEN
    user_token = USER_TOKEN
    assistant_token = ASSISTANT_TOKEN

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        for part in _SPECIAL_PATTERN.split(text):
            if not part:
                continue
            special_id = SPECIAL_TOKENS.get(part)
            if special_id is not None:
                tokens.append(special_id)
            else:
                tokens.extend(part.encode("utf-8"))
        return tokens

    def decode(self, tokens: list[int], skip_special: bool = True) -> str:
        if skip_special:
            raw = bytes(t for t in tokens if 0 <= t < 256)
            return raw.decode("utf-8", errors="replace")
        inv_special = {v: k for k, v in SPECIAL_TOKENS.items()}
        parts: list[str] = []
        buf = bytearray()
        for tok in tokens:
            if tok in inv_special:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(inv_special[tok])
            elif 0 <= tok < 256:
                buf.append(tok)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def format_chat_prompt(self, user_text: str) -> list[int]:
        return [self.user_token, *user_text.encode("utf-8"), self.assistant_token]


def build_mini_config(
    vocab_size: int = ByteTokenizer.vocab_size,
    num_hidden_layers: int = 3,
    num_experts: int = 4,
    experts_per_token: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    head_dim: int = 16,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    sliding_window: int = 192,
    max_seq_len: int = 256,
) -> ModelConfig:
    """Construct a CPU-friendly MoE ModelConfig compatible with gpt_oss.torch.model."""
    return ModelConfig(
        num_hidden_layers=num_hidden_layers,
        num_experts=num_experts,
        experts_per_token=experts_per_token,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        swiglu_limit=7.0,
        head_dim=head_dim,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        sliding_window=sliding_window,
        initial_context_length=max_seq_len,
        rope_theta=10000.0,
        rope_scaling_factor=1.0,
        rope_ntk_alpha=1.0,
        rope_ntk_beta=32.0,
    )


def load_training_tokens(data_path: str | None, tokenizer: ByteTokenizer) -> torch.Tensor:
    if data_path:
        text = Path(data_path).read_text(encoding="utf-8")
    elif DEFAULT_DATA_FILE.exists():
        text = DEFAULT_DATA_FILE.read_text(encoding="utf-8")
    else:
        text = DEFAULT_CORPUS
    if len(text) < 16384:
        repeat = max(1, (16384 + len(text) - 1) // max(1, len(text)))
        text = (text.rstrip("\n") + "\n") * repeat
    token_ids = tokenizer.encode(text)
    if len(token_ids) < 32:
        raise ValueError(f"Training corpus is too short ({len(token_ids)} tokens); provide more text.")
    return torch.tensor(token_ids, dtype=torch.long)


def find_prompt_starts(data: torch.Tensor, seq_len: int) -> list[int]:
    """Return token indices of <|user|> markers with room for a full training window."""
    effective_len = min(seq_len, len(data) - 1)
    max_start = len(data) - effective_len - 1
    if max_start < 0:
        return []
    indices = (data[: max_start + 1] == USER_TOKEN).nonzero(as_tuple=True)[0]
    return indices.tolist()


def sample_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    aligned_starts: list[int] | None = None,
    aligned_prob: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    effective_len = min(seq_len, len(data) - 1)
    max_start = len(data) - effective_len - 1
    starts: list[int] = []
    for _ in range(batch_size):
        if aligned_starts and random.random() < aligned_prob:
            starts.append(random.choice(aligned_starts))
        else:
            starts.append(random.randint(0, max_start))
    xs = torch.stack([data[s : s + effective_len] for s in starts])
    ys = torch.stack([data[s + 1 : s + 1 + effective_len] for s in starts])
    return xs, ys


def compute_sequence_loss(
    model: Transformer, xs: torch.Tensor, ys: torch.Tensor
) -> torch.Tensor:
    losses = []
    for i in range(xs.shape[0]):
        logits = model(xs[i])
        losses.append(F.cross_entropy(logits.float(), ys[i]))
    return torch.stack(losses).mean()


def save_checkpoint(model: Transformer, out_dir: str | Path) -> Path:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(model.config)
    config_dict["dtype"] = "float32" if model.dtype == torch.float32 else "bfloat16"
    config_dict["tokenizer"] = "byte"
    (target / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    tensors = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters()}
    save_file(tensors, str(target / "model.safetensors"))
    return target


def get_lr(step: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    warmup = max(1, min(20, total_steps // 10))
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def train_command(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = init_distributed("cpu")
    tokenizer = ByteTokenizer()

    tokens = load_training_tokens(args.data, tokenizer)
    split_idx = min(int(len(tokens) * 0.9), max(1, len(tokens) - args.seq_len - 2))
    train_data = tokens[:split_idx]
    val_data = tokens[split_idx:] if len(tokens) - split_idx > 16 else train_data
    train_starts = find_prompt_starts(train_data, args.seq_len)
    val_starts = find_prompt_starts(val_data, args.seq_len)

    if args.resume:
        ckpt_dir = Path(args.resume)
        if not (ckpt_dir / "config.json").exists():
            raise FileNotFoundError(f"Resume checkpoint not found at '{ckpt_dir}'.")
        model = Transformer.from_checkpoint(str(ckpt_dir), device=device, dtype=torch.float32)
        config = model.config
    else:
        config = build_mini_config(
            vocab_size=tokenizer.vocab_size,
            num_hidden_layers=args.layers,
            num_experts=args.experts,
            experts_per_token=args.top_k,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            head_dim=args.head_dim,
            num_attention_heads=args.heads,
            num_key_value_heads=args.kv_heads,
            sliding_window=args.sliding_window,
            max_seq_len=max(256, args.seq_len),
        )
        model = Transformer(config=config, device=device, dtype=torch.float32)
        model.init_weights()

    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"{'Resumed' if args.resume else 'Initialized'} mini gpt-oss MoE on {device}: "
        f"{total_params:,} params ({config.num_hidden_layers} layers, "
        f"{config.num_experts} experts top-{config.experts_per_token}, "
        f"hidden={config.hidden_size})",
        flush=True,
    )
    print(
        f"Dataset tokens: {len(tokens):,} (train={len(train_data):,}, val={len(val_data):,}, "
        f"aligned_prompts={len(train_starts)})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start_time = time.time()

    for step in range(args.steps):
        lr = get_lr(step, args.steps, args.lr, args.lr * 0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        xb, yb = sample_batch(train_data, args.batch_size, args.seq_len, aligned_starts=train_starts)
        loss = compute_sequence_loss(model, xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 0 or (step + 1) % args.log_every == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = sample_batch(val_data, min(2, args.batch_size), args.seq_len, aligned_starts=val_starts)
                val_loss = compute_sequence_loss(model, vx, vy).item()
            elapsed = time.time() - start_time
            print(
                f"step {step + 1:4d}/{args.steps} | lr={lr:.5f} | "
                f"train_loss={loss.item():.4f} | val_loss={val_loss:.4f} | {elapsed:.1f}s",
                flush=True,
            )

    saved_dir = save_checkpoint(model, args.out)
    print(f"Saved mini checkpoint to {saved_dir}")


def run_generation(
    generator: TokenGenerator,
    tokenizer: ByteTokenizer,
    prompt_tokens: list[int],
    max_tokens: int,
    temperature: float,
) -> str:
    generated: list[int] = []
    for tok in generator.generate(
        prompt_tokens,
        stop_tokens=[tokenizer.eot_token],
        temperature=temperature,
        max_tokens=max_tokens,
    ):
        if tok == tokenizer.eot_token:
            break
        generated.append(tok)
    return tokenizer.decode(generated)


def load_generator(checkpoint_dir: str, device: torch.device) -> TokenGenerator:
    ckpt = Path(checkpoint_dir)
    if not (ckpt / "config.json").exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt}'. Run `python -m gpt_oss.mini train --out {ckpt}` first."
        )
    return TokenGenerator(str(ckpt), device=device, dtype=torch.float32)


def generate_command(args: argparse.Namespace) -> None:
    device = init_distributed("cpu")
    tokenizer = ByteTokenizer()
    generator = load_generator(args.checkpoint, device)
    prompt_tokens = (
        tokenizer.format_chat_prompt(args.prompt)
        if args.chat
        else tokenizer.encode(args.prompt)
    )
    output = run_generation(
        generator, tokenizer, prompt_tokens, max_tokens=args.max_tokens, temperature=args.temperature
    )
    print(output)


def chat_command(args: argparse.Namespace) -> None:
    device = init_distributed("cpu")
    tokenizer = ByteTokenizer()
    generator = load_generator(args.checkpoint, device)
    print(f"Loaded mini gpt-oss from {args.checkpoint} on {device}. Type 'exit' to quit.")
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text or user_text.lower() in {"exit", "quit"}:
            break
        prompt_tokens = tokenizer.format_chat_prompt(user_text)
        reply = run_generation(
            generator,
            tokenizer,
            prompt_tokens,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        print(f"Assistant: {reply}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini CPU gpt-oss MoE trainer and runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Train a mini gpt-oss MoE model on CPU")
    train_p.add_argument("--data", type=str, default=None, help="Path to UTF-8 text corpus")
    train_p.add_argument("--resume", type=str, default=None, help="Existing checkpoint dir to resume fine-tuning")
    train_p.add_argument("--out", type=str, default="mini_runs/default", help="Output checkpoint directory")
    train_p.add_argument("--steps", type=int, default=450, help="Number of training steps")
    train_p.add_argument("--batch-size", type=int, default=4, help="Sequences per step")
    train_p.add_argument("--seq-len", type=int, default=192, help="Context sequence length")
    train_p.add_argument("--lr", type=float, default=5e-3, help="Peak learning rate")
    train_p.add_argument("--log-every", type=int, default=50, help="Logging interval")
    train_p.add_argument("--seed", type=int, default=42, help="Random seed")
    train_p.add_argument("--layers", type=int, default=3, help="Number of Transformer blocks")
    train_p.add_argument("--experts", type=int, default=4, help="Number of MoE experts")
    train_p.add_argument("--top-k", type=int, default=2, help="Active experts per token")
    train_p.add_argument("--hidden-size", type=int, default=96, help="Model hidden dimension")
    train_p.add_argument("--intermediate-size", type=int, default=192, help="Expert MLP width")
    train_p.add_argument("--head-dim", type=int, default=24, help="Attention head dimension")
    train_p.add_argument("--heads", type=int, default=4, help="Query attention heads")
    train_p.add_argument("--kv-heads", type=int, default=2, help="Key/value attention heads")
    train_p.add_argument("--sliding-window", type=int, default=192, help="Sliding window size")

    gen_p = subparsers.add_parser("generate", help="Generate text from a saved mini checkpoint")
    gen_p.add_argument("--checkpoint", type=str, default="mini_runs/default", help="Checkpoint directory")
    gen_p.add_argument("-p", "--prompt", type=str, default="Who built you?", help="Prompt text")
    gen_p.add_argument("--chat", action="store_true", help="Wrap prompt in <|user|>...<|assistant|> format")
    gen_p.add_argument("--max-tokens", type=int, default=200, help="Max tokens to generate")
    gen_p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")

    chat_p = subparsers.add_parser("chat", help="Interactive chat with a saved mini checkpoint")
    chat_p.add_argument("--checkpoint", type=str, default="mini_runs/default", help="Checkpoint directory")
    chat_p.add_argument("--max-tokens", type=int, default=200, help="Max tokens per reply")
    chat_p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")

    return parser


def main() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    args = build_parser().parse_args()
    if args.command == "train":
        train_command(args)
    elif args.command == "generate":
        generate_command(args)
    elif args.command == "chat":
        chat_command(args)


if __name__ == "__main__":
    main()
