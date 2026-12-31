<!-- 文件作用：说明 120M Dense-RDT SLM 训练包的结构、默认超参数、训练流程和 checkpoint 格式。 -->

# 120M Dense-RDT SLM 训练包

这个目录是从 `All-Main-Dense` 复制并收敛出来的 120M Dense 版本。它保留 RDT 循环深度、GQA、RoPE、RMSNorm、SwiGLU、FlashAttention2/SDPA、Transformer Engine FP8 路线、val loss、HF 风格 checkpoint 和异常退出保存机制。

默认假设词表大小为 `53376`。为了让总参数量接近 120M，默认关闭独立 MTP head；如果开启 MTP，会额外增加 `vocab_size * d_model`，约 54.7M 参数，并额外计算一套 MTP logits/loss。

一键脚本默认读取项目目录内的 `tokenizer.json`，如果旁边有 `tokenizer_config.json`，保存 checkpoint 时也会一并复制。

## 文件结构

- `train.py`：训练入口，包含环境检查、训练循环、val loss、checkpoint、恢复训练、RDT depth schedule。
- `Pretokenizer.py`：把 jsonl 数据预分词为 `tokens.bin`，并拆出单独验证集。
- `memory_test.py`：在目标 GPU 上测试 `seq_len=512/1024/2048`、`depth=4` 的最大安全 batch，写入 `config.txt`。
- `generate.py`：读取 checkpoint 做简单生成测试。
- `estimate_params.py`：估算并打印当前 Dense-RDT 参数量。
- `speed_estimate.py`：按当前结构估算 2B tokens 的计算量、step 数和训练耗时。
- `run_2b_train.sh`：服务器上一键预分词、显存测试并顺序跑完 A-E 五个训练阶段。
- `rdt_slm/`：模型、数据、环境检查、tokenizer 工具包。
- `step.md`：给小白直接复制命令使用的训练流程。

## 默认模型超参数

| 项目 | 值 |
|---|---:|
| vocab_size | 53376 |
| d_model | 1024 |
| n_heads | 16 |
| n_kv_heads | 4 |
| real_layers | 6 |
| ffn_dim | 2816 |
| activation | SwiGLU |
| norm | RMSNorm |
| pos_emb | RoPE |
| seq_len | 2048 |
| train recurrence depth | 2 -> 3 -> 4 |
| eval recurrence depth | 1-4 |
| tie_embeddings | true |
| MTP | 默认关闭 |

默认参数量约 `122.3M`。如果必须压到更接近 120.0M，需要继续调小 `ffn_hidden_size` 或改词表/输出头策略。

## 训练超参数

| 项目 | 默认值 |
|---|---:|
| optimizer | AdamW fused 优先 |
| lr | 3.0e-4 |
| warmup_tokens | 100,000,000 |
| min_lr_ratio | 0.1 |
| betas | 0.9, 0.95 |
| weight_decay | 0.1 |
| grad_clip | 1.0 |
| total_train_tokens | 2,000,000,000 |
| target_tokens_per_step | 262144 |
| save_every | 1000 step |
| keep_last_checkpoints | 3 |

AdamW 只对矩阵权重做 weight decay；RMSNorm、gate、decay 等一维参数不做 decay。RoPE cache 保持 FP32，只在 forward 取当前 slice 时转到计算 dtype。

## RDT 深度

最终深度在 `train.py` 文件顶部硬编码：

```python
RDT_DEPTH_START = 2
RDT_DEPTH_MID = 3
RDT_DEPTH_FINAL = 4
```

推荐分五段训练，保证每段 shape 固定，便于 `torch.compile` 和 CUDA kernel 复用：

| Stage | Token 进度 | seq_len | depth |
|---|---:|---:|---:|
| A | 0%-35% | 512 | 2 |
| B | 35%-50% | 1024 | 2 |
| C | 50%-70% | 1024 | 3 |
| D | 70%-75% | 2048 | 3 |
| E | 75%-100% | 2048 | 4 |

这就是 `2+1+1` 的 depth curriculum，同时 seq_len 从 512 生长到 2048。seq 和 depth 交错增长，不在同一个边界同时增加。每个阶段单独启动，阶段内 shape 固定，避免在同一进程里动态切 shape。

## MTP 时间开销

当前默认 `mtp_weight=0.0`，`use_mtp_head=False`，因此不会训练 MTP head，也不会计算 MTP logits/loss，基本不花训练时间。

只有显式传入 `--mtp_weight > 0` 时才会启用 MTP。启用后会额外做一套 `d_model -> vocab_size` 的输出头和 cross entropy，额外增加约 54.7M 参数；按当前 `2->3->4` schedule 粗略估算，训练计算量会再增加约 18% 左右，并额外占用 optimizer states 显存。

## FP8 路线

`--use_fp8_linears` 只使用 NVIDIA Transformer Engine 的真实 FP8 Linear：

- QKV/O projection：Transformer Engine Linear
- Dense SwiGLU FFN：Transformer Engine Linear
- FP8 recipe：HYBRID，forward E4M3，backward E5M2
- RMSNorm、attention softmax、loss、optimizer states 不使用 FP8

如果没有安装 Transformer Engine，脚本会自动关闭 FP8 Linear 并打印警告。

## 速度建议

- 安装 `flash-attn`，让注意力走 FlashAttention2；脚本启动时会打印 sanity check。
- 安装 `transformer_engine[pytorch]`，让 QKV/O 和 Dense FFN 走真 FP8。
- 默认一键脚本不启用 `torch.compile`，因为 PyTorch 2.8 的 CUDA Graph 捕获会和 RDT 循环复用产生冲突。想试编译可用 `USE_COMPILE=1 COMPILE_MODE=default ./run_2b_train.sh`，不要打开 `COMPILE_CUDAGRAPHS=1`。
- 用 `memory_test.py` 找最大安全 micro batch，保持 `target_tokens_per_step=262144`，尽量减少 `grad_accum_steps`。
- 90GB RAM 服务器默认使用 `--data_cache_gb 60`，训练数据按块懒加载 LRU 缓存，不会启动时一次性读完整数据集。
- CPU 预处理和训练数据预取默认建议 15 个 worker：`Pretokenizer.py --workers 15`，`train.py --prefetch_workers 15 --prefetch_batches 32`。
- 不要主动开 gradient checkpointing，只有显存测试 OOM 时再让脚本自动启用。
- 每个更新步合并检查 loss 和梯度范数。FP16 梯度溢出时降低缩放并重试同一批数据，最多重试 16 次。非有限 loss 或无法恢复的非有限梯度会终止训练。

2B tokens 按当前五阶段估算约为 `3.156 EFLOPs`。实际时间以训练日志中的 `tok/s` 为准，日志会打印 ETA。

## Checkpoint

默认每 1000 step 保存一次，异常退出时也会尽量保存，只保留最近 3 个 checkpoint。格式为 Hugging Face 仓库风格目录：

```text
runs/dense_rdt_120m/checkpoints/step_0001000/
  config.json
  generation_config.json
  pytorch_model.bin
  trainer_state.pt
  README.md
```

`runs/dense_rdt_120m/checkpoints/latest.json` 会指向最新 checkpoint。

### 续训和异步保存

- 预训练一键脚本 A–E 都自动续训。SFT 一键脚本用 `RESUME_LATEST=1` 续训。要另起实验，请指定新的 `OUT_DIR`。不要让多个进程同时写同一目录。
- 新版本按已消费的 token 或样本数定位数据。复现实验请保持数据、seed、batch、精度和训练计划一致。旧版本没有保存多线程取样顺序，首次迁移不能重现旧版原定的下一批数据。
- 训练线程在当前 CUDA 流上排入快照复制，后台线程等待复制完成，再写临时目录、发布完整目录、更新 latest.json 并清理旧档。只允许一份快照在途。复制会占用带宽，磁盘跟不上时下一次保存会等待，退出前也会等待。默认 122M FP32 参数和 AdamW 双矩需要约 1.37 GiB 额外主机内存，另计框架和缓存。内存紧张时可给两个 Python 训练入口加 `--sync_checkpoint`。
- 中断发生在 optimizer 更新中间时跳过紧急保存，以免写入部分更新的权重。强制杀进程、断电、磁盘故障时无法保证最新一步保存成功。重新启动时 `--resume_latest` 会按步数查找具备必要文件的完整目录。请只加载可信来源的 checkpoint。
- 分块交叉熵在训练反向阶段重算分块，减少保留的 FP32 中间张量，代价是额外计算。需要比较吞吐时可调整 `--logit_chunk_size`，0 关闭分块。SFT 显存不足时可加 `--gradient_checkpointing`。
- 预取器按提交顺序供给数据，CUDA 路径使用独立复制流、事件和固定页内存。可用 `--disable_prefetch` 对照。SFT 使用 DataLoader 预取，在 CPU 统计有效标签数，再按 microbatch 传输。
- 显存测试 v2 使用实际 tokenizer 词表、已初始化 AdamW 状态和两次累积反向。预训练一键脚本自动重测旧版配置。更换 GPU、精度、注意力后端、模型或分块设置后请用 `RUN_MEMORY_TEST=1` 重测。编译模式还可能占用额外显存。
- MFU 用实际深度、序列长度、输出头和因果注意力的有效三角区域估算，排除激活重算和优化器开销。日志吞吐排除验证时间，包含训练期间的数据等待和保存阻塞。SFT 的 tok/s 包括 padding。脚本默认 `PEAK_TFLOPS=419` 是参考值，请按实际 GPU 和精度填写非稀疏峰值，填 0 隐藏 MFU。混合 FP8/BF16 只有近似值。MFU 与设备忙碌时间占比是不同指标。
- GPU 复测建议固定 seed、序列长度、深度与 batch，跳过预热后比较多组日志的 tok/s、MFU、peak_alloc 和保存期间的吞吐。另用 GPU 监控工具查看利用率、显存和 H2D 与计算是否重叠。

### CPU 回归测试

在项目根目录执行。第二条使用完整模型、32 个输入 token、深度 4 和一次 AdamW 更新，需预留约 2 GiB 临时磁盘空间及数 GiB 主机内存。测试使用临时目录。

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' python tests/full_cpu_smoke.py
```
