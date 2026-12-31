"""CPU regressions. Run with CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train
import train_sft
from rdt_slm import RDTConfig, RDTLanguageModel
from rdt_slm.checkpoints import CheckpointWriter, latest_checkpoint_path
from rdt_slm.data import PackedTokenDataset, ThreadedBatchPrefetcher


def tiny_model():
    return RDTLanguageModel(RDTConfig(vocab_size=128, d_model=32, n_heads=4, n_kv_heads=2,
                                      n_layers=1, ffn_hidden_size=64, max_seq_len=32,
                                      use_fp8_linears=False, use_mtp_head=True))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.set_num_threads(2)

    def test_initialization_with_te_installed(self):
        with patch("rdt_slm.model.HAS_TRANSFORMER_ENGINE", True), patch("rdt_slm.model.te", torch.nn):
            model = tiny_model()
        for name, value in model.named_parameters():
            if name.endswith("norm.weight"):
                torch.testing.assert_close(value, torch.ones_like(value))

    def test_chunk_loss_gradients_and_storage(self):
        model = tiny_model()
        inputs = torch.randint(128, (2, 16))
        labels = inputs.roll(-1, 1)
        labels[0, :12] = -100
        def run(chunk):
            model.zero_grad(set_to_none=True)
            saved = []
            def pack(t):
                if t.ndim == 2 and t.shape[1] == 128 and t.shape[0] <= 32:
                    saved.append(t.numel())
                return t
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                loss = model(inputs, labels, recurrence_steps=2, return_logits=False,
                             mtp_labels=labels, mtp_weight=0.2, logit_chunk_size=chunk)["loss"]
            loss.backward()
            return loss.detach(), [p.grad for p in model.parameters()], sum(saved)
        full, ref, size = run(0)
        chunked, grads, small = run(5)
        torch.testing.assert_close(full, chunked)
        torch.testing.assert_close(ref, grads, atol=2e-6, rtol=1e-4)
        self.assertLess(small, size)
        for return_logits in (True, False):
            loss = model(inputs, torch.full_like(labels, -100), return_logits=return_logits,
                         logit_chunk_size=3)["loss"]
            self.assertEqual(loss.item(), 0)

    def test_prefetch(self):
        (self.root / "meta.json").write_text(json.dumps({"dtype": "uint16", "tokens": 8192}))
        np.arange(8192, dtype=np.uint16).tofile(self.root / "tokens.bin")
        ds = PackedTokenDataset(self.root)
        self.addCleanup(ds.close)
        def read(seed, workers, count):
            pre = ThreadedBatchPrefetcher(ds, batch_size=3, seq_len=15, device=torch.device("cpu"),
                                          seed=seed, seed_stride=45, mtp_offset=3, prefetch_batches=2,
                                          num_workers=workers)
            try:
                batches = [pre.next() for _ in range(count)]
                for b in batches:
                    self.assertTrue(torch.equal(b.input_ids + 3, b.mtp_labels))
                return [b.input_ids for b in batches]
            finally:
                pre.close()
        torch.testing.assert_close(read(17, 4, 7)[4:], read(17 + 4 * 45, 1, 3))
        with patch.object(ds, "sample_batch_cpu", side_effect=ValueError("failed")):
            with self.assertRaisesRegex(ValueError, "failed"):
                read(1, 1, 1)

    def test_write_failure(self):
        model = tiny_model()
        opt = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        def save(writer, step):
            return writer.save(self.root, model, opt, scaler, step, model.cfg, 1, None,
                               "test", tokens_seen=1)
        first = save(CheckpointWriter(True), 0)
        writer = CheckpointWriter()
        with patch("torch.save", side_effect=OSError("disk full")):
            save(writer, 1)
            with self.assertRaisesRegex(OSError, "disk full"):
                writer.close()
        self.assertEqual(latest_checkpoint_path(self.root), first)
        self.assertFalse((first.parent / "step_0000001").exists())
        (first.parent / "latest.json").write_text("{")
        self.assertEqual(latest_checkpoint_path(self.root), first)

    def test_resume(self):
        def run(module, args):
            with patch.object(sys, "argv", ["train"] + args.split()), contextlib.redirect_stdout(io.StringIO()):
                module.main()
        def compare(module, args, name):
            baseline, resumed = self.root / name, self.root / (name + "-resumed")
            run(module, f"{args} --out_dir {baseline}")
            mid = baseline / "checkpoints/step_0000001"
            run(module, f"{args} --resume {mid} --out_dir {resumed} --sync_checkpoint")
            for file in ("pytorch_model.bin", "trainer_state.pt"):
                def load(folder):
                    return torch.load(latest_checkpoint_path(folder) / file, weights_only=False)
                a, b = load(baseline), load(resumed)
                if file == "trainer_state.pt":
                    self.assertEqual(a.pop("reason"), b.pop("reason"))
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(len(list((baseline / "checkpoints").glob("step_*"))), 3)
            return baseline

        pre = compare(train, "--smoke --smoke_steps 4 --smoke_seq_len 16 --cpu_workers 2 "
                      "--logit_chunk_size 7 --val_batches 1 --save_every 1 --keep_last 3 "
                      "--warmup_tokens 64 --mtp_weight 0.1 --gradient_checkpointing", "pre")
        for split, n in (("train", 7), ("val", 1)):
            arr = np.random.default_rng(12).integers(0, 1024, size=(n, 17), dtype=np.int32)
            np.save(self.root / f"{split}_input_ids.npy", arr[:, :-1])
            arr[:, :5] = -100
            np.save(self.root / f"{split}_labels.npy", arr[:, 1:])
        compare(train_sft, f"--cpu_smoke --checkpoint {pre} --sft_data_dir {self.root} "
                "--num_workers 0 --seq_len 16 --total_steps 4 --micro_batch_size 2 --grad_accum_steps 2 "
                "--log_every 2 --val_every 3 --save_every 1 --keep_last 3 --logit_chunk_size 7", "sft")
    def test_cpu_bf16(self):
        model = tiny_model()
        model.set_gradient_checkpointing(True)
        x = torch.randint(128, (2, 16))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = model(x, x.roll(1, 1), return_logits=False, logit_chunk_size=5)["loss"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)

    def test_interrupt(self):
        args = ["train", "--smoke", "--cpu_workers", "2", "--val_batches", "1", "--smoke_steps", "3",
                "--smoke_seq_len", "16", "--out_dir", str(self.root)]
        original = torch.optim.AdamW.step
        calls = 0

        def broken_step(opt, *a, **kw):
            nonlocal calls
            calls += 1
            if calls == 2:
                with torch.no_grad():
                    opt.param_groups[0]["params"][0].zero_()
                raise KeyboardInterrupt
            return original(opt, *a, **kw)

        with patch.object(sys, "argv", args), patch.object(torch.optim.AdamW, "step", broken_step), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            train.main()
        self.assertIsNone(latest_checkpoint_path(self.root))

        calls = 0
        sample = train.SyntheticDataset.sample_batch

        def broken_read(*a, **kw):
            nonlocal calls
            calls += 1
            if calls == 5:
                raise KeyboardInterrupt
            return sample(*a, **kw)

        with patch.object(sys, "argv", args), patch.object(train.SyntheticDataset, "sample_batch", broken_read), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            train.main()
        saved = torch.load(latest_checkpoint_path(self.root) / "trainer_state.pt", weights_only=False)
        self.assertEqual((saved["step"], saved["tokens_seen"]), (0, 64))

    def test_weighted_validation(self):
        class MockModel(torch.nn.Module):
            def forward(self, inputs, labels, **kwargs):
                return {"main_loss": inputs.float().mean()}

        batches = [{"input_ids": torch.tensor([2]), "labels": torch.tensor([1, -100, -100])},
                   {"input_ids": torch.tensor([4]), "labels": torch.tensor([1, 2, 3])}]
        loss = train_sft.validate(MockModel(), batches, device=torch.device("cpu"), amp_dtype=torch.float32,
                                  recurrence_steps=1, val_steps=20, logit_chunk_size=0, use_fp8_linears=False)
        self.assertEqual(loss, 3.5)
