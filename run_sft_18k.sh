#!/usr/bin/env bash
# 文件作用：一键从原始 SFT JSONL 抽取样本，转成 ChatML 预分词数据，然后从当前预训练 checkpoint 启动全参 SFT。
# 用法：先设置 SFT_RAW_DIR 为你的原始 SFT 数据目录或 jsonl 文件路径，再执行 bash run_sft_18k.sh。
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

SFT_RAW_DIR="${SFT_RAW_DIR:-/root/autodl-tmp/deepctrl-sft-data/sft_data_zh.jsonl}"
IDENTITY_SFT="${IDENTITY_SFT-$PROJECT_DIR/dataset/rdt_solmen_self_identity_350.jsonl}"
IDENTITY_REPEAT="${IDENTITY_REPEAT:-2}"
SFT_EN_DIR="${SFT_EN_DIR:-}"
ENGLISH_FRACTION="${ENGLISH_FRACTION:-0.2}"
TOKENIZER="${TOKENIZER:-$PROJECT_DIR/tokenizer.json}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-$PROJECT_DIR/runs/dense_rdt_120m/checkpoints/latest.json}"
SFT_DATA_DIR="${SFT_DATA_DIR:-$PROJECT_DIR/data/sft_deepctrl_identity}"
OUT_DIR="${OUT_DIR:-$PROJECT_DIR/runs/dense_rdt_120m_sft}"
SAMPLE_SIZE="${SAMPLE_SIZE:-180000}"
SAMPLE_MODE="${SAMPLE_MODE:-reservoir}"
SEQ_LEN="${SEQ_LEN:-2048}"
DTYPE="${DTYPE:-bf16}"
MICRO_BATCH="${MICRO_BATCH:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-3e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
CPU_WORKERS="${CPU_WORKERS:-15}"
USE_COMPILE="${USE_COMPILE:-1}"
COMPILE_MODE="${COMPILE_MODE:-default}"
PEAK_TFLOPS="${PEAK_TFLOPS:-419}"
RESUME_LATEST="${RESUME_LATEST:-0}"

if [[ ! -f "$TOKENIZER" ]]; then
  echo "找不到 tokenizer：$TOKENIZER" >&2
  exit 1
fi
if [[ ! -e "$PRETRAIN_CKPT" && ! -f "$OUT_DIR/checkpoints/latest.json" ]]; then
  echo "找不到预训练 checkpoint：$PRETRAIN_CKPT" >&2
  exit 1
fi

if [[ ! -f "$SFT_DATA_DIR/train_input_ids.npy" || ! -f "$SFT_DATA_DIR/train_labels.npy" || ! -f "$SFT_DATA_DIR/val_input_ids.npy" || ! -f "$SFT_DATA_DIR/val_labels.npy" ]]; then
  if [[ ! -e "$SFT_RAW_DIR" ]]; then
    echo "找不到 SFT 原始数据：$SFT_RAW_DIR" >&2
    echo "请设置：export SFT_RAW_DIR=/path/to/sft/jsonl_or_dir" >&2
    exit 1
  fi
  english_args=()
  if [[ -n "$SFT_EN_DIR" ]]; then
    if [[ ! -e "$SFT_EN_DIR" ]]; then
      echo "找不到英文 SFT 数据：$SFT_EN_DIR" >&2
      exit 1
    fi
    english_args+=(--english_input "$SFT_EN_DIR" --english_fraction "$ENGLISH_FRACTION")
  fi
  identity_args=()
  if [[ -n "$IDENTITY_SFT" ]]; then
    if [[ ! -e "$IDENTITY_SFT" ]]; then
      echo "找不到自我描述 SFT 数据：$IDENTITY_SFT" >&2
      exit 1
    fi
    identity_args+=(--append_input "$IDENTITY_SFT" --append_repeat "$IDENTITY_REPEAT")
  fi
  python PrepareSFT.py \
    --input "$SFT_RAW_DIR" \
    "${english_args[@]}" \
    "${identity_args[@]}" \
    --tokenizer "$TOKENIZER" \
    --output_dir "$SFT_DATA_DIR" \
    --sample_size "$SAMPLE_SIZE" \
    --sample_mode "$SAMPLE_MODE" \
    --max_seq_len "$SEQ_LEN" \
    --val_fraction 0.05
else
  echo "跳过 SFT 预处理：已存在 $SFT_DATA_DIR"
fi

compile_args=()
if [[ "$USE_COMPILE" == "1" || "$USE_COMPILE" == "true" ]]; then
  compile_args+=(--compile --compile_mode "$COMPILE_MODE" --disable_compile_cudagraphs)
fi
resume_args=()
if [[ "$RESUME_LATEST" == "1" || "$RESUME_LATEST" == "true" ]]; then
  resume_args+=(--resume_latest)
fi

python train_sft.py \
  --sft_data_dir "$SFT_DATA_DIR" \
  --checkpoint "$PRETRAIN_CKPT" \
  "${resume_args[@]}" \
  --tokenizer "$TOKENIZER" \
  --out_dir "$OUT_DIR" \
  --seq_len "$SEQ_LEN" \
  --rdt_depth 4 \
  --epochs "$EPOCHS" \
  --micro_batch_size "$MICRO_BATCH" \
  --grad_accum_steps "$GRAD_ACCUM" \
  --lr "$LR" \
  --warmup_steps "$WARMUP_STEPS" \
  --min_lr_ratio 0.1 \
  --weight_decay 0.01 \
  --grad_clip 1.0 \
  --dtype "$DTYPE" \
  --use_fp8_linears \
  "${compile_args[@]}" \
  --num_workers "$CPU_WORKERS" \
  --log_every 10 \
  --val_every 100 \
  --val_steps 20 \
  --save_every 200 \
  --keep_last 3 \
  --peak_tflops "$PEAK_TFLOPS"
