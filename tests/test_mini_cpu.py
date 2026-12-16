import torch
import torch.nn.functional as F

from gpt_oss.mini import (
    ByteTokenizer,
    build_mini_config,
    run_generation,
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
