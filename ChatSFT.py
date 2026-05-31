"""
文件作用：本机 PyCharm 直接运行的 SFT 聊天脚本。
不需要传入命令行参数，默认读取 D:/RDT-120M/dense_rdt_120m_sft/checkpoints/latest.json，并进入对话模式。
"""

from __future__ import annotations

from types import SimpleNamespace

from InferSFT import DEFAULT_SYSTEM, TokenizerAdapter, choose_tokenizer, load_model, resolve_checkpoint, run_once


# 本机默认配置。PyCharm 里右键运行本文件即可。
CHECKPOINT = "D:/RDT-120M/dense_rdt_120m_sft/checkpoints/latest.json"
TOKENIZER = None
SYSTEM_PROMPT = DEFAULT_SYSTEM
DEPTH = 4
MAX_NEW_TOKENS = 192
TEMPERATURE = 0.55
TOP_K = 30
TOP_P = 0.85
REPETITION_PENALTY = 1.12
REPETITION_WINDOW = 256
DTYPE = "bf16"

# RTX 4060 本机通常没有 Transformer Engine / FlashAttention2，默认关闭更稳定。
DISABLE_FP8_LINEARS = True
DISABLE_FLASH_ATTN = True

# 120M 小模型多轮历史容易被上一轮坏输出污染，默认单轮对话。
USE_HISTORY = False
MAX_HISTORY_TURNS = 2


def build_args() -> SimpleNamespace:
    return SimpleNamespace(
        checkpoint=CHECKPOINT,
        tokenizer=TOKENIZER,
        system=SYSTEM_PROMPT,
        recurrence_steps=DEPTH,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        repetition_window=REPETITION_WINDOW,
        dtype=DTYPE,
        disable_fp8_linears=DISABLE_FP8_LINEARS,
        disable_flash_attn=DISABLE_FLASH_ATTN,
    )


def main() -> None:
    args = build_args()
    checkpoint = resolve_checkpoint(args.checkpoint)
    tokenizer_path = choose_tokenizer(checkpoint, args.tokenizer)
    tok = TokenizerAdapter(str(tokenizer_path))
    model, cfg, device, amp_dtype = load_model(args, checkpoint)

    print("SFT Chat 已启动。输入 exit 或 quit 退出。", flush=True)
    print("命令：/clear 清空历史；/history on 开启历史；/history off 关闭历史。", flush=True)
    print("提示：默认不使用历史，因为 120M 小模型很容易被上一轮坏输出污染。", flush=True)
    print(f"checkpoint={checkpoint}", flush=True)
    print(f"device={device} dtype={DTYPE} depth={DEPTH}", flush=True)

    history: list[tuple[str, str]] = []
    use_history = USE_HISTORY

    while True:
        try:
            user_text = input("\n用户> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        command = user_text.lower()
        if command in {"exit", "quit"}:
            print("已退出。")
            break
        if command == "/clear":
            history.clear()
            print("已清空历史。", flush=True)
            continue
        if command == "/history on":
            use_history = True
            print(f"已开启历史，最多保留最近 {MAX_HISTORY_TURNS} 轮。", flush=True)
            continue
        if command == "/history off":
            use_history = False
            history.clear()
            print("已关闭历史，并清空历史。", flush=True)
            continue
        if not user_text:
            continue

        active_history = history[-MAX_HISTORY_TURNS:] if use_history else []
        answer = run_once(args, model, cfg, tok, device, amp_dtype, user_text, active_history)
        print(f"\n助手> {answer}", flush=True)
        history.append((user_text, answer))


if __name__ == "__main__":
    main()
