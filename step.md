<!-- 文件作用：给小白看的 120M Dense-RDT 训练流程，按顺序复制命令即可运行。 -->

# 120M Dense-RDT 训练流程

下面命令默认你已经把整个 `All-Main-120M-Dense` 文件夹上传到服务器，并进入了这个目录。

## 1. 创建环境

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

RTX 5090 是 Blackwell/sm_120，需要确认 PyTorch、CUDA、flash-attn、Transformer Engine 的 wheel 支持 sm_120。H800 优先 CUDA 12.8 + BF16/FP8 路线。

推荐优先使用 NVIDIA PyTorch NGC 容器；如果用 venv，可以在装好匹配的 PyTorch 后再装：

```bash
pip install ninja packaging psutil
MAX_JOBS=4 pip install flash-attn --no-build-isolation
MAX_JOBS=4 NVTE_BUILD_THREADS_PER_JOB=1 NVTE_CUDA_ARCHS=120 pip install --no-build-isolation "transformer_engine[pytorch]"
```

安装后用下面命令确认：

```bash
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
import flash_attn
print("flash_attn ok")
import transformer_engine.pytorch as te
print("transformer_engine ok")
PY
```

## 2. 准备数据

jsonl 每行至少包含一个 `text` 字段。下面命令会生成训练集和验证集 tokens：

```bash
python Pretokenizer.py \
  --input /data/train/*.jsonl \
  --tokenizer /data/tokenizer.json \
  --output_dir data/train_tokens \
  --val_output_dir data/val_tokens \
  --text_key text \
  --append_eos \
  --val_fraction 0.001 \
  --val_min_docs_per_file 1 \
  --workers 15 \
  --worker_queue_size 120
```

生成后应该看到：

```text
data/train_tokens/tokens.bin
data/train_tokens/meta.json
data/val_tokens/tokens.bin
data/val_tokens/meta.json
```

## 3. 跑显存测试

```bash
python memory_test.py \
  --out config.txt \
  --seq_lens 512 1024 2048 \
  --dtype bf16 \
  --recurrence_steps 4 \
  --target_tokens_per_step 262144 \
  --reserve_gb 1.0 \
  --max_batch 128
```

这个测试包含 activation、gradient、AdamW optimizer states 和 optimizer.step 显存峰值。训练脚本会读取 `config.txt` 里的 batch 配置。

## 4. 跑一次冒烟测试

```bash
python train.py \
  --smoke \
  --smoke_steps 1 \
  --val_batches 1 \
  --out_dir runs/smoke_test \
  --disable_fp8_linears
```

如果服务器已经装好 Transformer Engine，可以去掉 `--disable_fp8_linears`。

## 5. 估算训练耗时

```bash
python speed_estimate.py
```

如果你的普通 Dense 同样 tokens 约 10 小时：

```bash
python speed_estimate.py --dense_hours 10
```

训练开始后，用真实日志里的 `tok/s` 再估一次：

```bash
python speed_estimate.py --tok_s 15000
```

## 6. 一键正式训练

下面命令会自动按 A/B/C/D/E 顺序跑完，不需要手动切 stage。A 到 E 都会自动使用 `--resume_latest`。

```bash
chmod +x run_2b_train.sh
./run_2b_train.sh
```

如果 tokenizer 或数据路径不同：

```bash
RAW_DATA_DIR=/root/autodl-tmp/CCI3-HQ/data \
TOKENIZER=/root/autodl-tmp/All-Main-120M-Dense/tokenizer.json \
./run_2b_train.sh
```

如果已经预分词和显存测试过，脚本会自动跳过；要强制重跑：

```bash
RUN_PRETOKENIZE=1 RUN_MEMORY_TEST=1 ./run_2b_train.sh
```

默认不启用 `torch.compile`，避免 PyTorch 2.8 CUDA Graph 和 RDT 循环复用冲突。想试编译时用：

```bash
USE_COMPILE=1 COMPILE_MODE=default ./run_2b_train.sh
```

## 7. 手动训练 Stage A

Stage A 训练 0%-35% tokens，`seq_len=512`，`depth=2`。默认总训练量是 2B tokens。

```bash
python train.py \
  --stage A \
  --data_dir data/train_tokens \
  --val_data_dir data/val_tokens \
  --tokenizer /data/tokenizer.json \
  --out_dir runs/dense_rdt_120m \
  --config_txt config.txt \
  --total_steps 100000 \
  --total_train_tokens 2000000000 \
  --dtype bf16 \
  --use_fp8_linears \
  --prefetch_workers 15 \
  --prefetch_batches 32 \
  --data_cache_gb 60 \
  --val_data_cache_gb 0 \
  --data_cache_block_mb 64 \
  --peak_tflops 419
```

## 8. 手动训练 Stage B

Stage B 从最新 checkpoint 恢复，训练 35%-50% tokens，`seq_len=1024`，`depth=2`。

```bash
python train.py \
  --stage B \
  --data_dir data/train_tokens \
  --val_data_dir data/val_tokens \
  --tokenizer /data/tokenizer.json \
  --out_dir runs/dense_rdt_120m \
  --config_txt config.txt \
  --total_steps 100000 \
  --total_train_tokens 2000000000 \
  --dtype bf16 \
  --use_fp8_linears \
  --prefetch_workers 15 \
  --prefetch_batches 32 \
  --data_cache_gb 60 \
  --val_data_cache_gb 0 \
  --data_cache_block_mb 64 \
  --peak_tflops 419 \
  --resume_latest
```

## 9. 手动训练 Stage C

Stage C 从最新 checkpoint 恢复，训练 50%-70% tokens，`seq_len=1024`，`depth=3`。

```bash
python train.py \
  --stage C \
  --data_dir data/train_tokens \
  --val_data_dir data/val_tokens \
  --tokenizer /data/tokenizer.json \
  --out_dir runs/dense_rdt_120m \
  --config_txt config.txt \
  --total_steps 100000 \
  --total_train_tokens 2000000000 \
  --dtype bf16 \
  --use_fp8_linears \
  --prefetch_workers 15 \
  --prefetch_batches 32 \
  --data_cache_gb 60 \
  --val_data_cache_gb 0 \
  --data_cache_block_mb 64 \
  --peak_tflops 419 \
  --resume_latest
```

## 10. 手动训练 Stage D

Stage D 从最新 checkpoint 恢复，训练 70%-75% tokens，`seq_len=2048`，`depth=3`。

```bash
python train.py \
  --stage D \
  --data_dir data/train_tokens \
  --val_data_dir data/val_tokens \
  --tokenizer /data/tokenizer.json \
  --out_dir runs/dense_rdt_120m \
  --config_txt config.txt \
  --total_steps 100000 \
  --total_train_tokens 2000000000 \
  --dtype bf16 \
  --use_fp8_linears \
  --prefetch_workers 15 \
  --prefetch_batches 32 \
  --data_cache_gb 60 \
  --val_data_cache_gb 0 \
  --data_cache_block_mb 64 \
  --peak_tflops 419 \
  --resume_latest
```

## 11. 手动训练 Stage E

Stage E 从最新 checkpoint 恢复，训练 75%-100% tokens，`seq_len=2048`，`depth=4`。

```bash
python train.py \
  --stage E \
  --data_dir data/train_tokens \
  --val_data_dir data/val_tokens \
  --tokenizer /data/tokenizer.json \
  --out_dir runs/dense_rdt_120m \
  --config_txt config.txt \
  --total_steps 100000 \
  --total_train_tokens 2000000000 \
  --dtype bf16 \
  --use_fp8_linears \
  --prefetch_workers 15 \
  --prefetch_batches 32 \
  --data_cache_gb 60 \
  --val_data_cache_gb 0 \
  --data_cache_block_mb 64 \
  --peak_tflops 419 \
  --resume_latest
```

## 12. 查看最新 checkpoint

```bash
cat runs/dense_rdt_120m/checkpoints/latest.json
```

实际 checkpoint 目录类似：

```text
runs/dense_rdt_120m/checkpoints/step_0001000/
```

只会保留最近 3 个 checkpoint。

## 13. 生成测试

```bash
python Infer.py \
  --checkpoint runs/dense_rdt_120m/checkpoints/latest.json \
  --depth 4 \
  --prompt "你好，介绍一下循环深度 Transformer。" \
  --max_new_tokens 128
```

## 14. 从当前 checkpoint 做 SFT

先停止预训练进程。按一次 `Ctrl+C`，训练脚本会尝试保存最近完成的更新。如果优化器正在更新参数，则保留上次完整存档。等待进程退出后再重启。

把原始 SFT JSONL 文件或目录路径填到 `SFT_RAW_DIR`，脚本会自动抽取 18000 条，转成 ChatML，并启动全参 SFT：

```bash
cd /root/autodl-tmp/All-Main-120M-Dense

export SFT_RAW_DIR=/root/autodl-tmp/minimind_dataset/sft_t2t_mini.jsonl
export IDENTITY_SFT=/root/autodl-tmp/All-Main-120M-Dense/dataset/rdt_solmen_self_identity_350.jsonl
export IDENTITY_REPEAT=2
export PRETRAIN_CKPT=/root/autodl-tmp/All-Main-120M-Dense/runs/dense_rdt_120m/checkpoints/latest.json

bash run_sft_18k.sh
```

如果中文和英文 SFT 数据是两个目录，并且想固定抽 20% 英文：

```bash
export SFT_RAW_DIR=/root/autodl-tmp/SFT/chinese
export SFT_EN_DIR=/root/autodl-tmp/SFT/english
export ENGLISH_FRACTION=0.2

bash run_sft_18k.sh
```

SFT 输出目录：

```text
runs/dense_rdt_120m_sft/checkpoints/latest.json
```

如果 SFT 中断后要继续：

```bash
RESUME_LATEST=1 bash run_sft_18k.sh
```

SFT 推理：

```bash
python InferSFT.py \
  --checkpoint runs/dense_rdt_120m_sft/checkpoints/latest.json \
  --depth 4 \
  --prompt "请介绍一下你自己。" \
  --max_new_tokens 256 \
  --temperature 0.7 \
  --top_k 40 \
  --top_p 0.9
```

交互模式：

```bash
python InferSFT.py \
  --checkpoint runs/dense_rdt_120m_sft/checkpoints/latest.json \
  --interactive \
  --depth 4
```

Windows 本机如果 checkpoint 放在 `D:\RDT-120M`，可以直接：

```powershell
python InferSFT.py --prompt "请介绍一下你自己。" --max_new_tokens 256
```

如果 checkpoint 目录里没有复制 tokenizer，就显式指定项目内 tokenizer：

```bash
python Infer.py \
  --checkpoint runs/dense_rdt_120m/checkpoints/latest.json \
  --tokenizer tokenizer.json \
  --depth 4 \
  --prompt "你好，介绍一下循环深度 Transformer。" \
  --max_new_tokens 128
```

