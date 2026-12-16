import torch
import torch.nn.functional as F

from gpt_oss.cloud_train import (
    build_preset_config,
    get_cloud_tokenizer,
    get_vocab_size,
    main as cloud_main,
)
from gpt_oss.mini import (
    ByteTokenizer,
    build_mini_config,
    find_prompt_starts,
    run_generation,
    sample_batch,
    save_checkpoint,
)
from gpt_oss.torch.model import TokenGenerator, Transformer
from gpt_oss.torch.utils import init_distributed


def test_init_distributed_cpu():
    device = init_distributed("cpu")
    assert device.type == "cpu"


def test_byte_tokenizer_roundtrip():
    tok = ByteTokenizer()
    text = "<|user|>Hello café!<|assistant|>Hi!<|eos|>"
    ids = tok.encode(text)
    assert ids[0] == tok.user_token
    assert ids[-1] == tok.eot_token
    assert tok.decode(ids, skip_special=False) == text
    assert tok.decode(ids, skip_special=True) == "Hello café!Hi!"


def test_mini_transformer_train_save_and_generate(tmp_path):
    torch.manual_seed(0)
    tok = ByteTokenizer()
    cfg = build_mini_config(
        vocab_size=tok.vocab_size,
        num_hidden_layers=2,
        num_experts=2,
        experts_per_token=1,
        hidden_size=32,
        intermediate_size=64,
        head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        sliding_window=16,
        max_seq_len=64,
    )
    model = Transformer(cfg, device=torch.device("cpu"), dtype=torch.float32)
    model.init_weights()

    x = torch.tensor(tok.encode("Hello gpt-oss!"), dtype=torch.long)
    logits = model(x[:-1])
    loss = F.cross_entropy(logits, x[1:])
    assert torch.isfinite(loss)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None or "mlp" in name
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"

    ckpt_dir = save_checkpoint(model, tmp_path / "mini_ckpt")
    gen = TokenGenerator(str(ckpt_dir), device=torch.device("cpu"))
    out = run_generation(gen, tok, tok.encode("Hi"), max_tokens=8, temperature=0.0)
    assert isinstance(out, str)


def test_prompt_aligned_sampling_and_resume(tmp_path):
    tok = ByteTokenizer()
    corpus = "<|user|>hi<|assistant|>hello<|eos|>\n<|user|>bye<|assistant|>see you<|eos|>\n" * 6
    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    starts = find_prompt_starts(data, seq_len=24)
    assert starts
    xb, yb = sample_batch(data, batch_size=4, seq_len=24, aligned_starts=starts, aligned_prob=1.0)
    assert xb.shape == (4, 24)
    assert yb.shape == (4, 24)
    assert (xb[:, 0] == tok.user_token).all()

    cfg = build_mini_config(
        vocab_size=tok.vocab_size,
        num_hidden_layers=1,
        num_experts=2,
        experts_per_token=1,
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        sliding_window=32,
        max_seq_len=64,
    )
    model = Transformer(cfg, device=torch.device("cpu"), dtype=torch.float32)
    model.init_weights()
    ckpt_dir = save_checkpoint(model, tmp_path / "resume_ckpt")
    resumed = Transformer.from_checkpoint(str(ckpt_dir), device=torch.device("cpu"), dtype=torch.float32)
    assert resumed.config.hidden_size == 16


def test_cloud_500m_param_count_and_tiny_e2e(tmp_path, monkeypatch):
    enc = get_cloud_tokenizer("cl100k_base")
    cfg_500m = build_preset_config("500m", vocab_size=get_vocab_size(enc), seq_len=256)
    with torch.device("meta"):
        model_500m = Transformer(cfg_500m, device=torch.device("meta"), dtype=torch.float32)
    total_params = sum(p.numel() for p in model_500m.parameters())
    assert 490_000_000 <= total_params <= 510_000_000, f"Unexpected 500M param count: {total_params}"

    # Verify gradient checkpointing + local cloud_train pipeline on tiny preset
    corpus_file = tmp_path / "code.txt"
    corpus_file.write_text("def add(a, b):\n    return a + b\n" * 20, encoding="utf-8")
    out_dir = tmp_path / "cloud_out"

    monkeypatch.setattr(
        "sys.argv",
        [
            "cloud_train",
            "train",
            "--preset",
            "tiny",
            "--tokenizer",
            "gpt2",
            "--dataset",
            "local",
            "--data",
            str(corpus_file),
            "--steps",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--seq-len",
            "16",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ],
    )
    cloud_main()
    assert (out_dir / "config.json").exists()
    assert (out_dir / "model.safetensors").exists()

    monkeypatch.setattr(
        "sys.argv",
        [
            "cloud_train",
            "generate",
            "--checkpoint",
            str(out_dir),
            "-p",
            "def add",
            "--max-tokens",
            "4",
            "--device",
            "cpu",
        ],
    )
    cloud_main()
