#!/usr/bin/env bash
# 文件作用：一键启动 120M Dense-RDT 的 2B tokens 全流程训练。
# 它会自动预分词、显存测试，并按 A/B/C/D/E 五个固定阶段顺序训练；后续阶段自动从 latest checkpoint 恢复。

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

RAW_DATA_DIR="${RAW_DATA_DIR:-/root/autodl-tmp/CCI3-HQ/data}"
TOKENIZER="${TOKENIZER:-$PROJECT_DIR/tokenizer.json}"
OUT_DIR="${OUT_DIR:-runs/dense_rdt_120m}"
CONFIG_TXT="${CONFIG_TXT:-config.txt}"
TOTAL_TOKENS="${TOTAL_TOKENS:-2000000000}"
TOTAL_STEPS="${TOTAL_STEPS:-100000}"
PEAK_TFLOPS="${PEAK_TFLOPS:-419}"
DTYPE="${DTYPE:-bf16}"
USE_COMPILE="${USE_COMPILE:-0}"
COMPILE_MODE="${COMPILE_MODE:-default}"
COMPILE_CUDAGRAPHS="${COMPILE_CUDAGRAPHS:-0}"
RUN_PRETOKENIZE="${RUN_PRETOKENIZE:-auto}"
RUN_MEMORY_TEST="${RUN_MEMORY_TEST:-auto}"
TEXT_KEY="${TEXT_KEY:-text}"
VAL_FRACTION="${VAL_FRACTION:-0.001}"
CPU_WORKERS="${CPU_WORKERS:-15}"
PREFETCH_WORKERS="${PREFETCH_WORKERS:-15}"
PREFETCH_BATCHES="${PREFETCH_BATCHES:-32}"
DATA_CACHE_GB="${DATA_CACHE_GB:-60}"
VAL_DATA_CACHE_GB="${VAL_DATA_CACHE_GB:-0}"
DATA_CACHE_BLOCK_MB="${DATA_CACHE_BLOCK_MB:-64}"
LOG_EVERY="${LOG_EVERY:-20}"
VAL_EVERY="${VAL_EVERY:-500}"
VAL_BATCHES="${VAL_BATCHES:-4}"

if [[ ! -f "$TOKENIZER" ]]; then
  echo "找不到 tokenizer：$TOKENIZER" >&2
  exit 1
fi

should_pretokenize=0
if [[ "$RUN_PRETOKENIZE" == "1" || "$RUN_PRETOKENIZE" == "true" ]]; then
  should_pretokenize=1
elif [[ "$RUN_PRETOKENIZE" == "auto" ]]; then
  if [[ ! -s data/train_tokens/tokens.bin || ! -s data/val_tokens/tokens.bin || ! -f data/train_tokens/meta.json || ! -f data/val_tokens/meta.json ]]; then
    should_pretokenize=1
  fi
fi

if [[ "$should_pretokenize" == "1" ]]; then
  [[ -d "$RAW_DATA_DIR" ]] || { echo "找不到数据目录：$RAW_DATA_DIR" >&2; exit 1; }
  mapfile -t JSONL_FILES < <(find "$RAW_DATA_DIR" -type f -name "*.jsonl" | sort)
  if [[ "${#JSONL_FILES[@]}" -lt 1 ]]; then
    echo "数据目录下没有找到 jsonl：$RAW_DATA_DIR" >&2
    exit 1
  fi
  python Pretokenizer.py \
    --input "${JSONL_FILES[@]}" \
    --tokenizer "$TOKENIZER" \
    --output_dir data/train_tokens \
    --val_output_dir data/val_tokens \
    --text_key "$TEXT_KEY" \
    --append_eos \
    --val_fraction "$VAL_FRACTION" \
    --val_min_docs_per_file 1 \
    --workers "$CPU_WORKERS" \
    --worker_queue_size "$((CPU_WORKERS * 8))"
else
  echo "跳过预分词：已存在 data/train_tokens 和 data/val_tokens，RUN_PRETOKENIZE=$RUN_PRETOKENIZE"
fi

should_memory_test=0
if [[ "$RUN_MEMORY_TEST" == "1" || "$RUN_MEMORY_TEST" == "true" ]]; then
  should_memory_test=1
elif [[ "$RUN_MEMORY_TEST" == "auto" ]]; then
  if [[ ! -f "$CONFIG_TXT" ]] || ! grep -q dense_rdt_120m_config_txt_v2 "$CONFIG_TXT"; then
    should_memory_test=1
  fi
fi

if [[ "$should_memory_test" == "1" ]]; then
  python memory_test.py \
    --tokenizer "$TOKENIZER" \
    --out "$CONFIG_TXT" \
    --seq_lens 512 1024 2048 \
    --dtype "$DTYPE" \
    --recurrence_steps 4 \
    --target_tokens_per_step 262144 \
    --reserve_gb 1.0 \
    --max_batch 128
else
  echo "跳过显存测试：已存在 $CONFIG_TXT，RUN_MEMORY_TEST=$RUN_MEMORY_TEST"
fi

run_stage() {
  local stage="$1"
  shift
  local compile_args=()
  if [[ "$USE_COMPILE" == "1" || "$USE_COMPILE" == "true" ]]; then
    compile_args+=(--compile --compile_mode "$COMPILE_MODE")
    if [[ "$COMPILE_CUDAGRAPHS" == "1" || "$COMPILE_CUDAGRAPHS" == "true" ]]; then
      compile_args+=(--compile_cudagraphs)
    else
      compile_args+=(--disable_compile_cudagraphs)
    fi
  fi
  python train.py \
    --stage "$stage" \
    --data_dir data/train_tokens \
    --val_data_dir data/val_tokens \
    --tokenizer "$TOKENIZER" \
    --out_dir "$OUT_DIR" \
    --config_txt "$CONFIG_TXT" \
    --total_steps "$TOTAL_STEPS" \
    --total_train_tokens "$TOTAL_TOKENS" \
    --dtype "$DTYPE" \
    --use_fp8_linears \
    "${compile_args[@]}" \
    --cpu_workers "$CPU_WORKERS" \
    --prefetch_workers "$PREFETCH_WORKERS" \
    --prefetch_batches "$PREFETCH_BATCHES" \
    --data_cache_gb "$DATA_CACHE_GB" \
    --val_data_cache_gb "$VAL_DATA_CACHE_GB" \
    --data_cache_block_mb "$DATA_CACHE_BLOCK_MB" \
    --log_every "$LOG_EVERY" \
    --val_every "$VAL_EVERY" \
    --val_batches "$VAL_BATCHES" \
    --peak_tflops "$PEAK_TFLOPS" \
    "$@"
}

run_stage A --resume_latest
run_stage B --resume_latest
run_stage C --resume_latest
run_stage D --resume_latest
run_stage E --resume_latest
