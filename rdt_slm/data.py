"""
文件作用：读取 Pretokenizer.py 生成的 tokens.bin，并为 train.py 提供随机 packed batch。
数据始终以 memmap 流式读取；可选 LRU 块缓存只会按需加载热数据，不会启动时整文件进 RAM。
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


MAX_DATA_CACHE_GB = 60.0


@dataclass
class TokenBatch:
    input_ids: torch.Tensor
    labels: torch.Tensor
    mtp_labels: torch.Tensor | None = None

    def to_device(self, device: torch.device) -> "TokenBatch":
        if device.type == "cuda":
            return TokenBatch(
                input_ids=self.input_ids.to(device, non_blocking=True),
                labels=self.labels.to(device, non_blocking=True),
                mtp_labels=self.mtp_labels.to(device, non_blocking=True) if self.mtp_labels is not None else None,
            )
        return TokenBatch(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            mtp_labels=self.mtp_labels.to(device) if self.mtp_labels is not None else None,
        )


class TokenBlockCache:
    """按固定 token 块做懒加载 LRU 缓存，严格限制 Python 进程内缓存字节数。"""

    def __init__(self, tokens: np.memmap, *, max_cache_gb: float, block_mb: int):
        max_cache_gb = min(MAX_DATA_CACHE_GB, max(0.0, float(max_cache_gb)))
        self.tokens = tokens
        self.itemsize = int(tokens.dtype.itemsize)
        self.max_bytes = int(max_cache_gb * 1024**3)
        requested_block_bytes = max(1, int(block_mb)) * 1024**2
        if self.max_bytes > 0:
            requested_block_bytes = min(requested_block_bytes, self.max_bytes)
        self.block_items = max(1, requested_block_bytes // self.itemsize)
        self.blocks: OrderedDict[int, np.ndarray] = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.lock = threading.RLock()

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0

    def _load_block(self, block_id: int) -> np.ndarray:
        start = block_id * self.block_items
        end = min(start + self.block_items, len(self.tokens))
        return np.asarray(self.tokens[start:end]).copy()

    def _get_block(self, block_id: int) -> np.ndarray:
        with self.lock:
            block = self.blocks.get(block_id)
            if block is not None:
                self.blocks.move_to_end(block_id)
                self.hits += 1
                return block
            self.misses += 1
            block = self._load_block(block_id)
            self.blocks[block_id] = block
            self.bytes += int(block.nbytes)
            while self.bytes > self.max_bytes and self.blocks:
                _, old = self.blocks.popitem(last=False)
                self.bytes -= int(old.nbytes)
            return block

    def read_span(self, start: int, length: int) -> np.ndarray:
        if not self.enabled:
            raise RuntimeError("TokenBlockCache is disabled")
        start = int(start)
        length = int(length)
        if length < 1:
            return np.empty((0,), dtype=self.tokens.dtype)
        out = np.empty((length,), dtype=self.tokens.dtype)
        written = 0
        pos = start
        end_pos = start + length
        while pos < end_pos:
            block_id = pos // self.block_items
            block_offset = pos - block_id * self.block_items
            block = self._get_block(block_id)
            take = min(end_pos - pos, len(block) - block_offset)
            out[written : written + take] = block[block_offset : block_offset + take]
            written += take
            pos += take
        return out

    def info(self) -> dict[str, float | int | bool]:
        with self.lock:
            requests = self.hits + self.misses
            hit_rate = self.hits / requests if requests else 0.0
            return {
                "enabled": self.enabled,
                "max_cache_gb": self.max_bytes / 1024**3,
                "current_cache_gb": self.bytes / 1024**3,
                "block_mb": self.block_items * self.itemsize / 1024**2,
                "blocks": len(self.blocks),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
            }


class PackedTokenDataset:
    def __init__(self, data_dir: str | Path, *, cache_gb: float = 0.0, cache_block_mb: int = 64):
        data_dir = Path(data_dir)
        meta_path = data_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"missing {meta_path}")
        bin_path = data_dir / "tokens.bin"
        if not bin_path.exists():
            raise FileNotFoundError(f"missing {bin_path}")
        self.data_dir = data_dir
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dtype = np.dtype(self.meta["dtype"])
        self.tokens = np.memmap(bin_path, mode="r", dtype=dtype)
        if int(self.meta.get("tokens", len(self.tokens))) != len(self.tokens):
            raise ValueError(f"tokens.bin length does not match {meta_path}")
        if len(self.tokens) < 2:
            raise ValueError("token stream must contain at least two tokens")
        self.cache = TokenBlockCache(self.tokens, max_cache_gb=cache_gb, block_mb=cache_block_mb) if cache_gb > 0 else None

    def cache_info(self) -> dict[str, float | int | bool]:
        if self.cache is None:
            return {"enabled": False}
        return self.cache.info()

    def close(self) -> None:
        if self.cache is not None:
            with self.cache.lock:
                self.cache.blocks.clear()
                self.cache.bytes = 0
        mmap_obj = getattr(self.tokens, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()

    def _read_random_rows(self, starts: np.ndarray, total_len: int) -> np.ndarray:
        if self.cache is None or not self.cache.enabled:
            offsets = np.arange(total_len, dtype=np.int64)
            indices = starts.astype(np.int64)[:, None] + offsets[None, :]
            return np.asarray(self.tokens[indices], dtype=np.int64)
        chunk = np.empty((len(starts), total_len), dtype=np.int64)
        for row, start in enumerate(starts):
            chunk[row] = self.cache.read_span(int(start), total_len).astype(np.int64, copy=False)
        return chunk

    def sample_batch_cpu(
        self,
        batch_size: int,
        seq_len: int,
        *,
        rng: torch.Generator | None = None,
        mtp_offset: int = 0,
        pin_memory: bool = False,
    ) -> TokenBatch:
        max_offset = max(1, int(mtp_offset))
        high = len(self.tokens) - seq_len - max_offset + 1
        if high < 1:
            raise ValueError(f"dataset has {len(self.tokens)} tokens, too small for seq_len={seq_len}, mtp_offset={mtp_offset}")
        starts = torch.randint(0, high, (batch_size,), generator=rng).numpy()
        total_len = seq_len + max_offset
        batch = torch.from_numpy(self._read_random_rows(starts, total_len))

        input_ids = batch[:, :seq_len].contiguous()
        labels = batch[:, 1 : seq_len + 1].contiguous()
        mtp_labels = None
        if mtp_offset > 1:
            mtp_labels = batch[:, mtp_offset : mtp_offset + seq_len].contiguous()
        # contiguous() on a sliced pinned batch can allocate pageable memory.
        if pin_memory:
            input_ids = input_ids.pin_memory()
            labels = labels.pin_memory()
            if mtp_labels is not None:
                mtp_labels = mtp_labels.pin_memory()
        return TokenBatch(input_ids=input_ids, labels=labels, mtp_labels=mtp_labels)

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        rng: torch.Generator | None = None,
        mtp_offset: int = 0,
    ) -> TokenBatch:
        return self.sample_batch_cpu(
            batch_size,
            seq_len,
            rng=rng,
            mtp_offset=mtp_offset,
            pin_memory=device.type == "cuda",
        ).to_device(device)


class ThreadedBatchPrefetcher:
    """固定 batch/seq/mtp_offset 的 CPU 多线程预取器；shape 改变时由 train.py 重建。"""

    def __init__(
        self,
        dataset: PackedTokenDataset,
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        seed: int,
        mtp_offset: int,
        prefetch_batches: int,
        num_workers: int = 15,
        seed_stride: int = 1,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.device = device
        self.mtp_offset = int(mtp_offset)
        self.num_workers = max(1, int(num_workers))
        self.pool = ThreadPoolExecutor(self.num_workers, thread_name_prefix="rdt-read")
        self.seed = int(seed)
        self.seed_stride = seed_stride
        self.pending = deque()
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.copier = ThreadPoolExecutor(1, thread_name_prefix="rdt-h2d") if self.stream else None
        for _ in range(max(1, prefetch_batches)):
            self._submit()
        if self.copier:
            self.ready = self.copier.submit(self._transfer, self.pending.popleft())

    def _submit(self):
        # Assign seeds on submission so completion order cannot change sample order.
        rng = torch.Generator().manual_seed(self.seed)
        self.seed += self.seed_stride
        self.pending.append(self.pool.submit(
            self.dataset.sample_batch_cpu, self.batch_size, self.seq_len, rng=rng,
            mtp_offset=self.mtp_offset, pin_memory=self.stream is not None,
        ))

    def _transfer(self, future):
        cpu = future.result()
        with torch.cuda.stream(self.stream):
            return cpu.to_device(self.device), self.stream.record_event()

    def next(self) -> TokenBatch:
        self._submit()
        future = self.pending.popleft()
        if not self.copier:
            return future.result()
        batch, event = self.ready.result()
        self.ready = self.copier.submit(self._transfer, future)
        current = torch.cuda.current_stream(self.device)
        current.wait_event(event)
        for tensor in (batch.input_ids, batch.labels, batch.mtp_labels):
            if tensor is not None:
                tensor.record_stream(current)
        return batch

    def close(self) -> None:
        # Never unmap tokens.bin while a reader is still running.
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.copier:
            self.copier.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()
