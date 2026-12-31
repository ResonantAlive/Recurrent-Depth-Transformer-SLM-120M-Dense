"""Single-writer checkpoint publication shared by pretraining and SFT."""
import copy
import json
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


def list_checkpoints(out_dir):
    def step(path):
        return int(path.stem[5:])

    files = ("config.json", "pytorch_model.bin", "trainer_state.pt")
    complete = []
    for path in (out_dir / "checkpoints").glob("step_*"):
        if re.fullmatch(r"step_\d+\.pt", path.name) and path.is_file():
            complete.append(path)
        elif re.fullmatch(r"step_\d+", path.name) and all((path / f).is_file() for f in files):
            complete.append(path)
    return sorted(complete, key=step)


def latest_checkpoint_path(out_dir):
    root = out_dir / "checkpoints"
    checkpoints = list_checkpoints(out_dir)
    if checkpoints:
        # A crash between renaming a complete directory and updating latest.json is safe.
        return checkpoints[-1]
    if (root / "latest.pt").is_file():
        return root / "latest.pt"
    if (root / "latest.json").exists() or any(root.glob("step_*")):
        raise RuntimeError(f"No complete checkpoint in {root}")
    return None


def resume_checkpoint(out_dir, resume, resume_latest):
    existing = latest_checkpoint_path(out_dir)
    if resume:
        path = Path(resume)
        if path.name == "latest.json":
            path = path.parent.parent / json.loads(path.read_text(encoding="utf-8"))["checkpoint"]
        elif path.is_dir() and not (path / "trainer_state.pt").exists():
            base = path.parent if path.name == "checkpoints" else path
            path = latest_checkpoint_path(base)
            if path is None:
                raise FileNotFoundError(f"No checkpoint in {base}")
        if existing and path.resolve() != existing.resolve():
            raise ValueError("从其他 checkpoint 分支训练时请指定新的 --out_dir")
        return path
    if existing and not resume_latest:
        raise RuntimeError("输出目录已有 checkpoint，请使用 --resume_latest 或指定新目录")
    return existing


def load_weights(model, state):
    result = model.load_state_dict(state, strict=False)
    # TE adds serialization metadata when switching between TE and torch linears.
    mismatch = [k for k in result.missing_keys + result.unexpected_keys if not k.endswith("._extra_state")]
    if mismatch:
        raise RuntimeError(f"Checkpoint/model mismatch: {mismatch[:8]}")


def _snapshot(value, memo):
    if isinstance(value, torch.Tensor):
        # Preserve tied embedding/head storage without copying it twice.
        key = (value.device, value.data_ptr(), value.shape, value.stride(), value.dtype)
        if key not in memo:
            if value.is_cuda:
                buf = torch.empty_like(value, device="cpu", pin_memory=True)
                buf.copy_(value.detach(), non_blocking=True)
            else:
                buf = value.detach().clone()
            memo[key] = buf
        return memo[key]
    if isinstance(value, dict):
        result = type(value)((k, _snapshot(v, memo)) for k, v in value.items())
        if hasattr(value, "_metadata"):
            result._metadata = copy.deepcopy(value._metadata)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(v, memo) for v in value)
    return copy.deepcopy(value)


class CheckpointWriter:
    """At most one CPU snapshot in flight. Only the training thread touches model state."""

    def __init__(self, synchronous=False):
        self.pool = None if synchronous else ThreadPoolExecutor(1, thread_name_prefix="rdt-save")
        self.pending = None

    def check(self):
        if self.pending is not None and self.pending.done():
            self.wait()

    def wait(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def close(self):
        try:
            self.wait()
        finally:
            if self.pool:
                self.pool.shutdown()

    def save(self, out_dir, model, optimizer, scaler, step, cfg, keep_last, tokenizer_path,
             reason, **progress):
        self.wait()
        root = out_dir / "checkpoints"
        root.mkdir(parents=True, exist_ok=True)
        final = root / f"step_{step:07d}"
        if final.exists() or final.with_suffix(".pt").exists():
            raise FileExistsError(f"Refusing to overwrite {final}")
        raw = getattr(model, "_orig_mod", model)
        trainer = dict(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), step=step,
                       rng_cpu=torch.random.get_rng_state(), reason=reason,
                       rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                       **progress)
        states = (raw.state_dict(), trainer)
        event = None
        if self.pool:
            # Enqueue copies on the training stream before any further parameter updates.
            states = _snapshot(states, {})
            if next(raw.parameters()).is_cuda:
                event = torch.cuda.current_stream().record_event()
        args = (event, final, states, copy.deepcopy(cfg), tokenizer_path, keep_last)
        if self.pool:
            self.pending = self.pool.submit(_publish, *args)
        else:
            _publish(*args)
        return final


def _publish(event, final, states, cfg, tokenizer_path, keep_last):
    if event is not None:
        event.synchronize()
    weights, trainer = states
    root = final.parent
    out_dir = root.parent
    sft = "samples_seen" in trainer
    config = dict(cfg.to_dict(), model_type="dense_rdt_slm", architectures=["RDTLanguageModel"])
    generation = dict(max_length=cfg.max_seq_len, do_sample=True,
                      temperature=0.7 if sft else 0.8, top_k=40 if sft else 50)
    with tempfile.TemporaryDirectory(dir=root, prefix=".saving-") as tmp:
        stage = Path(tmp)
        (stage / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (stage / "generation_config.json").write_text(json.dumps(generation, indent=2), encoding="utf-8")
        (stage / "README.md").write_text("# Dense-RDT SLM\n\nLoad with rdt_slm.model.RDTLanguageModel.\n")
        torch.save(weights, stage / "pytorch_model.bin")
        torch.save(trainer, stage / "trainer_state.pt")
        if tokenizer_path:
            src = Path(tokenizer_path)
            shutil.copy2(src, stage / src.name)
            extra = src.with_name("tokenizer_config.json")
            if extra.is_file():
                shutil.copy2(extra, stage / extra.name)
        os.replace(stage, final)
    latest = {k: trainer[k] for k in ("step", "samples_seen", "tokens_seen") if k in trainer}
    latest["checkpoint"] = str(final.relative_to(out_dir))
    for path, data in ((out_dir / "config.json", config), (root / "latest.json", latest)):
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    old = [p for p in list_checkpoints(out_dir) if p != final]
    for path in old[:max(0, len(old) + 1 - keep_last)]:
        try:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        except OSError as exc:
            print(f"清理 checkpoint 失败: {exc}", flush=True)
    print(f"已保存 checkpoint：{final}", flush=True)
