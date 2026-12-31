"""Run from the project root with PYTHONPATH=. CUDA_VISIBLE_DEVICES='' python tests/full_cpu_smoke.py."""
import gc
import tempfile
from pathlib import Path

import torch

from rdt_slm import RDTConfig, RDTLanguageModel
from rdt_slm.checkpoints import CheckpointWriter, latest_checkpoint_path
from rdt_slm.tokenizer_utils import TokenizerAdapter
from train import build_weight_decay_param_groups, load_checkpoint


def main():
    torch.manual_seed(3407)
    torch.set_num_threads(2)
    tok = TokenizerAdapter("tokenizer.json")
    cfg = RDTConfig(vocab_size=tok.vocab_size, use_fp8_linears=False, use_flash_attn=False)
    data = torch.tensor([tok.encode("今天的天空很蓝。The sky is blue. " * 4)[:33]])
    assert data.shape == (1, 33)

    def initialize():
        model = RDTLanguageModel(cfg)
        opt = torch.optim.AdamW(build_weight_decay_param_groups(model, 0.1), lr=1e-4, foreach=False)
        return model, opt, torch.amp.GradScaler("cuda", enabled=False)

    def loss():
        return model(data[:, :-1], data[:, 1:], recurrence_steps=4, return_logits=False,
                     logit_chunk_size=16)["main_loss"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model, opt, scaler = initialize()
        before = loss()
        before.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            expected = loss()
        print(model.num_parameters(), "loss before/after", before.item(), expected.item(), "norm", norm.item())
        del before
        writer = CheckpointWriter()
        writer.save(root, model, opt, scaler, 0, cfg, 1, "tokenizer.json", "test",
                    tokens_seen=32, current_seq_len=32, current_depth=4)
        with torch.no_grad():
            model.embed.weight.zero_()
        writer.close()
        del model, opt, scaler
        gc.collect()
        model, opt, scaler = initialize()
        ckpt = latest_checkpoint_path(root)
        assert (ckpt / "tokenizer.json").is_file()
        assert load_checkpoint(model, opt, scaler, ckpt, torch.device("cpu")) == (1, 32, 32, 4)
        with torch.no_grad():
            torch.testing.assert_close(loss(), expected, atol=0, rtol=0)
        print("Full-size CPU checkpoint round-trip passed")


if __name__ == "__main__":
    main()
