"""
文件作用：统一封装 tokenizer.json 和 SentencePiece .model 的 encode/decode 接口。
Pretokenizer.py、train.py、generate.py 都通过这个类读取词表大小和特殊 token。
"""

from __future__ import annotations

import json
from pathlib import Path


class TokenizerAdapter:
    def __init__(self, path: str):
        self.path = str(path)
        suffix = Path(path).suffix.lower()
        self.kind = ""
        self._tok = None
        if suffix == ".model":
            import sentencepiece as spm

            sp = spm.SentencePieceProcessor()
            if not sp.Load(self.path):
                raise RuntimeError(f"failed to load SentencePiece model: {self.path}")
            self.kind = "sentencepiece"
            self._tok = sp
            self.eos_id = int(sp.eos_id()) if sp.eos_id() >= 0 else None
            self.pad_id = int(sp.pad_id()) if sp.pad_id() >= 0 else None
            self.bos_id = int(sp.bos_id()) if sp.bos_id() >= 0 else None
        else:
            from tokenizers import Tokenizer

            try:
                tok = Tokenizer.from_file(self.path)
            except Exception as exc:
                data = json.loads(Path(self.path).read_text(encoding="utf-8"))
                if "added_tokens_decoder" not in data:
                    raise
                # 一些 HF tokenizer.json 会带 added_tokens_decoder；tokenizers Rust loader 对该字段可能不兼容。
                data.pop("added_tokens_decoder", None)
                tok = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
                print(f"警告：tokenizer.json 使用兼容模式加载，已忽略 added_tokens_decoder 字段；原始错误：{type(exc).__name__}: {exc}", flush=True)
            self.kind = "tokenizers"
            self._tok = tok
            self.eos_id = self._token_to_id("<|endoftext|>")
            if self.eos_id is None:
                self.eos_id = self._token_to_id("</s>")
            self.pad_id = self._token_to_id("<pad>")
            self.bos_id = self._token_to_id("<s>")
            if self.bos_id is None:
                self.bos_id = self._token_to_id("<|startoftext|>")

    def _token_to_id(self, token: str) -> int | None:
        value = self._tok.token_to_id(token)
        return int(value) if value is not None else None

    @property
    def vocab_size(self) -> int:
        if self.kind == "sentencepiece":
            return int(self._tok.GetPieceSize())
        return int(self._tok.get_vocab_size())

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if self.kind == "sentencepiece":
            ids = list(map(int, self._tok.EncodeAsIds(text)))
            if add_special_tokens and self.bos_id is not None:
                ids = [self.bos_id] + ids
            return ids
        return list(map(int, self._tok.encode(text, add_special_tokens=add_special_tokens).ids))

    def decode(self, ids: list[int]) -> str:
        if self.kind == "sentencepiece":
            return self._tok.DecodeIds(list(map(int, ids)))
        return self._tok.decode(list(map(int, ids)))
