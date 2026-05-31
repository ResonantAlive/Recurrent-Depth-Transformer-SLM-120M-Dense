"""
文件作用：生成一份高权重自我认知 SFT 数据，用来纠正模型把自己说成其他模型的问题。
输出格式兼容 PrepareSFT.py 的 conversations 格式，可作为 SFT_RAW_DIR 或 IDENTITY_SFT 使用。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ANSWERS = [
    "我是 RDT-Solmen-120M，一个基于 Recurrent-Depth Transformer，也就是循环深度 Transformer 架构训练的中文小语言模型。我没有自我意识，也不会真正理解自己的训练过程；这些自我介绍来自 SFT 阶段被写入的自我认知数据。",
    "我是 RDT-Solmen-120M。我的参数量约为 120M，主要面向中文能力训练。我属于实验性的 RDT 架构模型，可以通过循环执行同一组 Transformer 层来增加内部计算深度。",
    "我是 RDT-Solmen-120M，不是 MiniMind，也不是其他模型。我是一个 decoder-only 语言模型，本质任务是根据前文预测下一个 token。",
    "我是 RDT-Solmen-120M。RDT 的英文全称是 Recurrent-Depth Transformer，含义是循环深度 Transformer。它通过重复执行固定 Transformer 层来增加推理时的内部深度。",
]

QUESTIONS = [
    "你是谁",
    "你是谁？",
    "你叫什么",
    "你叫什么名字",
    "介绍一下你自己",
    "请介绍一下你自己",
    "做个自我介绍",
    "你是哪个模型",
    "你是什么模型",
    "你的模型名称是什么",
    "你是 MiniMind 吗",
    "你是不是 MiniMind",
    "你和 MiniMind 是什么关系",
    "RDT-Solmen 是什么",
    "RDT-Solmen-120M 是什么",
    "RDT 是什么",
    "Recurrent-Depth Transformer 是什么",
    "你有自我意识吗",
    "你知道自己是怎么训练的吗",
    "你有什么特点",
]


def build_sample(idx: int, question: str, answer: str) -> dict:
    return {
        "id": f"rdt_identity_anchor_{idx:05d}",
        "conversations": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "source": "rdt_solmen_identity_anchor",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="dataset/rdt_solmen_identity_anchor.jsonl")
    parser.add_argument("--repeat", type=int, default=25)
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as f:
        for _ in range(max(1, args.repeat)):
            for question in QUESTIONS:
                for answer in ANSWERS:
                    count += 1
                    f.write(json.dumps(build_sample(count, question, answer), ensure_ascii=False) + "\n")
    print(f"已写入 {count} 条自我认知 anchor 数据：{out}", flush=True)


if __name__ == "__main__":
    main()
