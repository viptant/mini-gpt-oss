"""Cloud GPU trainer and runner for 125M-500M gpt-oss MoE models (Google Colab / Kaggle).

Streams open-source equivalents of Qwen pretraining & coding corpora
(FineWeb-Edu, CodeParrot Python code, and Python Alpaca instructions)
without downloading multi-terabyte archives to disk.

Usage on Google Colab (T4 / L4 / A100 GPU):
    python -m gpt_oss.cloud_train train --preset 500m --dataset qwen-mix --steps 500 --out runs/gpt_oss_500m
    python -m gpt_oss.cloud_train generate --checkpoint runs/gpt_oss_500m -p "def binary_search("
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import tiktoken
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from gpt_oss.tokenizer import get_tokenizer as get_harmony_tokenizer
from gpt_oss.torch.model import ModelConfig, TokenGenerator, Transformer


def get_cloud_tokenizer(name: str) -> tiktoken.Encoding:
    if name == "o200k_harmony":
        return get_harmony_tokenizer()
    if name in {"cl100k_base", "gpt2"}:
        return tiktoken.get_encoding(name)
    raise ValueError(f"Unsupported tokenizer '{name}'. Choose from: cl100k_base, o200k_harmony, gpt2.")


def get_vocab_size(enc: tiktoken.Encoding) -> int:
    return getattr(enc, "n_vocab", 201088)


def build_preset_config(preset: str, vocab_size: int, seq_len: int = 512) -> ModelConfig:
    """Build a ModelConfig preset sized for cloud GPUs or quick local verification."""
    presets = {
        "500m": dict(
            num_hidden_layers=12,
            num_experts=8,
            experts_per_token=2,
            hidden_size=768,
            intermediate_size=1472,
            head_dim=64,
            num_attention_heads=12,
            num_key_value_heads=4,
            sliding_window=256,
        ),
        "125m": dict(
            num_hidden_layers=8,
            num_experts=4,
            experts_per_token=2,
            hidden_size=512,
            intermediate_size=1024,
            head_dim=64,
            num_attention_heads=8,
            num_key_value_heads=2,
            sliding_window=256,
        ),
        "tiny": dict(
            num_hidden_layers=2,
            num_experts=2,
            experts_per_token=1,
            hidden_size=32,
            intermediate_size=64,
            head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            sliding_window=64,
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(presets)}")
    spec = presets[preset]
    return ModelConfig(
        num_hidden_layers=spec["num_hidden_layers"],
        num_experts=spec["num_experts"],
        experts_per_token=spec["experts_per_token"],
        vocab_size=vocab_size,
        hidden_size=spec["hidden_size"],
        intermediate_size=spec["intermediate_size"],
        swiglu_limit=7.0,
        head_dim=spec["head_dim"],
        num_attention_heads=spec["num_attention_heads"],
        num_key_value_heads=spec["num_key_value_heads"],
        sliding_window=spec["sliding_window"],
        initial_context_length=max(512, seq_len),
        rope_theta=10000.0,
        rope_scaling_factor=1.0,
        rope_ntk_alpha=1.0,
        rope_ntk_beta=32.0,
    )


def format_code_instruction(row: dict) -> str:
    instruction = (row.get("instruction") or "").strip()
    extra = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if extra:
        return f"### Instruction:\n{instruction}\n\n### Input:\n{extra}\n\n### Response:\n{output}"
    return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"


def iter_hf_streams(dataset_mode: str) -> list[tuple[float, Iterator[str]]]:
    """Create weighted streaming text iterators from ungated Hugging Face datasets."""
    from datasets import load_dataset

    def stream_field(repo: str, name: str | None, field: str, formatter=None) -> Iterator[str]:
        while True:
            kwargs = {"split": "train", "streaming": True}
            if name is not None:
                kwargs["name"] = name
            ds = load_dataset(repo, **kwargs)
            for row in ds:
                text = formatter(row) if formatter else row.get(field, "")
                if text and isinstance(text, str) and text.strip():
                    yield text

    if dataset_mode == "qwen-mix":
        return [
            (0.55, stream_field("HuggingFaceFW/fineweb-edu", "sample-10BT", "text")),
            (0.30, stream_field("codeparrot/codeparrot-clean", None, "content")),
            (0.15, stream_field("iamtarun/python_code_instructions_18k_alpaca", None, "output", format_code_instruction)),
        ]
    if dataset_mode == "code-only":
        return [
            (0.70, stream_field("codeparrot/codeparrot-clean", None, "content")),
            (0.30, stream_field("iamtarun/python_code_instructions_18k_alpaca", None, "output", format_code_instruction)),
        ]
    if dataset_mode == "fineweb-only":
        return [(1.0, stream_field("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"))]
    raise ValueError(f"Unknown dataset mode '{dataset_mode}'.")


class StreamingSequenceBatcher:
    """Packs streaming text documents or a local text file into fixed-length token batches."""

    def __init__(
        self,
        enc: tiktoken.Encoding,
        seq_len: int,
        dataset_mode: str,
        local_data_path: str | None = None,
    ):
        self.enc = enc
        self.seq_len = seq_len
        self.eot = enc.eot_token
        self.buffer: list[int] = []
        self.local_tokens: list[int] | None = None

        if dataset_mode == "local":
            if not local_data_path:
                raise ValueError("--data is required when --dataset local is selected.")
            raw_text = Path(local_data_path).read_text(encoding="utf-8")
            toks = enc.encode(raw_text, allowed_special="all")
            if len(toks) < seq_len + 2:
                repeat = max(1, (seq_len * 4 + len(toks)) // max(1, len(toks)))
                toks = (toks + [self.eot]) * repeat
            self.local_tokens = toks
            self.streams = []
        else:
            self.streams = iter_hf_streams(dataset_mode)
            self.weights = [w for w, _ in self.streams]

    def _refill(self, min_tokens: int) -> None:
        while len(self.buffer) < min_tokens:
            chosen_iter = random.choices([s for _, s in self.streams], weights=self.weights, k=1)[0]
            doc = next(chosen_iter)
            self.buffer.extend(self.enc.encode(doc, disallowed_special=()))
            self.buffer.append(self.eot)

    def next_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.local_tokens is not None:
            max_start = len(self.local_tokens) - self.seq_len - 1
            starts = [random.randint(0, max_start) for _ in range(batch_size)]
            xs = torch.stack([torch.tensor(self.local_tokens[s : s + self.seq_len], dtype=torch.long) for s in starts])
            ys = torch.stack([torch.tensor(self.local_tokens[s + 1 : s + 1 + self.seq_len], dtype=torch.long) for s in starts])
            return xs.to(device), ys.to(device)

        needed = batch_size * (self.seq_len + 1)
        self._refill(needed)
        xs_list, ys_list = [], []
        for _ in range(batch_size):
            chunk = self.buffer[: self.seq_len + 1]
            del self.buffer[: self.seq_len]
            xs_list.append(torch.tensor(chunk[:-1], dtype=torch.long))
            ys_list.append(torch.tensor(chunk[1:], dtype=torch.long))
        return torch.stack(xs_list).to(device), torch.stack(ys_list).to(device)


def save_cloud_checkpoint(model: Transformer, out_dir: str | Path, tokenizer_name: str) -> Path:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    cfg = asdict(model.config)
    cfg["dtype"] = "float32" if model.dtype == torch.float32 else "bfloat16"
    cfg["tokenizer"] = tokenizer_name
    (target / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tensors = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters()}
    save_file(tensors, str(target / "model.safetensors"))
    return target


def create_optimizer(model: Transformer, lr: float, weight_decay: float, use_8bit: bool) -> torch.optim.Optimizer:
    if use_8bit:
        try:
            import bitsandbytes as bnb

            print("Using bitsandbytes AdamW8bit optimizer to save GPU VRAM.", flush=True)
            return bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=weight_decay)
        except ImportError:
            print("bitsandbytes not found; using standard PyTorch AdamW.", flush=True)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def get_lr(step: int, total_steps: int, max_lr: float) -> float:
    warmup = max(1, min(50, total_steps // 10))
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def train_command(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    enc = get_cloud_tokenizer(args.tokenizer)
    vocab_size = get_vocab_size(enc)

    if args.resume:
        model = Transformer.from_checkpoint(args.resume, device=device, dtype=torch.float32)
        config = model.config
    else:
        config = build_preset_config(args.preset, vocab_size=vocab_size, seq_len=args.seq_len)
        model = Transformer(config=config, device=device, dtype=torch.float32)
        model.init_weights()

    model.gradient_checkpointing = use_cuda and not args.no_grad_ckpt
    total_params = sum(p.numel() for p in model.parameters())

    amp_dtype = None
    scaler = None
    if use_cuda:
        major, _ = torch.cuda.get_device_capability(0)
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        if amp_dtype == torch.float16:
            scaler = torch.amp.GradScaler("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"GPU: {gpu_name} (SM {major}x) | AMP={amp_dtype} | "
            f"grad_checkpointing={model.gradient_checkpointing}",
            flush=True,
        )

    print(
        f"Model preset={args.preset} | tokenizer={args.tokenizer} (vocab={vocab_size:,}) | "
        f"params={total_params:,}",
        flush=True,
    )

    batcher = StreamingSequenceBatcher(
        enc=enc,
        seq_len=args.seq_len,
        dataset_mode=args.dataset,
        local_data_path=args.data,
    )
    optimizer = create_optimizer(
        model, lr=args.lr, weight_decay=0.05, use_8bit=use_cuda and not args.no_8bit_adam
    )

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(
        f"Dataset={args.dataset} | steps={args.steps} | "
        f"tokens/step={tokens_per_step:,} (micro_batch={args.batch_size} x accum={args.grad_accum} x seq={args.seq_len})",
        flush=True,
    )

    start_time = time.time()
    tokens_seen = 0
    for step in range(args.steps):
        lr = get_lr(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            xb, yb = batcher.next_batch(args.batch_size, device)
            micro_loss_sum = 0.0
            for i in range(xb.shape[0]):
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(xb[i])
                        loss = F.cross_entropy(logits.float(), yb[i]) / (xb.shape[0] * args.grad_accum)
                else:
                    logits = model(xb[i])
                    loss = F.cross_entropy(logits.float(), yb[i]) / (xb.shape[0] * args.grad_accum)

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                micro_loss_sum += loss.item()
            step_loss += micro_loss_sum
            tokens_seen += xb.numel()

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step == 0 or (step + 1) % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.time() - start_time
            tok_per_sec = tokens_seen / max(1e-6, elapsed)
            print(
                f"step {step + 1:4d}/{args.steps} | lr={lr:.6f} | loss={step_loss:.4f} | "
                f"tokens={tokens_seen:,} ({tok_per_sec:,.0f} tok/s) | {elapsed:.1f}s",
                flush=True,
            )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
            saved = save_cloud_checkpoint(model, args.out, args.tokenizer)
            print(f"Saved intermediate checkpoint to {saved}", flush=True)

    saved = save_cloud_checkpoint(model, args.out, args.tokenizer)
    print(f"Training complete. Saved checkpoint to {saved}", flush=True)


def generate_command(args: argparse.Namespace) -> None:
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    cfg_json = json.loads((Path(args.checkpoint) / "config.json").read_text(encoding="utf-8"))
    tok_name = args.tokenizer or cfg_json.get("tokenizer", "cl100k_base")
    enc = get_cloud_tokenizer(tok_name)

    generator = TokenGenerator(args.checkpoint, device=device, dtype=torch.float32)
    prompt_tokens = enc.encode(args.prompt, disallowed_special=())
    generated: list[int] = []
    for tok in generator.generate(
        prompt_tokens,
        stop_tokens=[enc.eot_token],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    ):
        if tok == enc.eot_token:
            break
        generated.append(tok)
    print(args.prompt + enc.decode(generated))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cloud GPU trainer/generator for 125M-500M gpt-oss")
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="Pretrain gpt-oss MoE on streaming HF datasets or local text")
    tr.add_argument("--preset", type=str, default="500m", choices=["500m", "125m", "tiny"])
    tr.add_argument("--tokenizer", type=str, default="cl100k_base", choices=["cl100k_base", "o200k_harmony", "gpt2"])
    tr.add_argument("--dataset", type=str, default="qwen-mix", choices=["qwen-mix", "code-only", "fineweb-only", "local"])
    tr.add_argument("--data", type=str, default=None, help="Local UTF-8 file when --dataset local")
    tr.add_argument("--resume", type=str, default=None, help="Checkpoint dir to resume training")
    tr.add_argument("--out", type=str, default="runs/gpt_oss_500m", help="Output checkpoint directory")
    tr.add_argument("--steps", type=int, default=500, help="Optimizer steps")
    tr.add_argument("--batch-size", type=int, default=1, help="Micro-batch size per accumulation step")
    tr.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    tr.add_argument("--seq-len", type=int, default=256, help="Sequence context length")
    tr.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    tr.add_argument("--log-every", type=int, default=10, help="Logging interval")
    tr.add_argument("--save-every", type=int, default=100, help="Checkpoint save interval (0=end only)")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", type=str, default=None, help="Force 'cpu' or auto-detect CUDA")
    tr.add_argument("--no-grad-ckpt", action="store_true", help="Disable activation checkpointing")
    tr.add_argument("--no-8bit-adam", action="store_true", help="Disable 8-bit AdamW even if available")

    gen = sub.add_parser("generate", help="Generate code/text from a saved cloud checkpoint")
    gen.add_argument("--checkpoint", type=str, required=True, help="Checkpoint directory")
    gen.add_argument("-p", "--prompt", type=str, default="def binary_search(", help="Prompt prefix")
    gen.add_argument("--max-tokens", type=int, default=128)
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--tokenizer", type=str, default=None)
    gen.add_argument("--device", type=str, default=None)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        train_command(args)
    elif args.command == "generate":
        generate_command(args)


if __name__ == "__main__":
    main()
