---
trigger: ["OOM", "Out of memory", "oom-kill", "Cannot allocate", "HBM", "内存溢出"]
component: NPU
priority: high
---
# NPU OOM 排查策略

## 第一步：区分 Host OOM 与 Device OOM
- Host OOM: 查 dmesg / syslog，关键词 `oom-kill`、`Out of memory`
- Device OOM (HBM): 查 /var/log/npu/slog/ 下的 device 日志，关键词 `HBM`、`memory alloc failed`

## 第二步：Host OOM 排查
1. 检查 `num_workers` 是否过大（建议 ≤ 8）
2. 检查是否启用了 shared_memory
3. 用 `free -h` 和 `top` 确认物理内存是否充足

## 第三步：Device OOM (HBM) 排查
1. 检查 batch_size 是否超出单卡 HBM 容量
2. 检查 model_parallel / pipeline_parallel 配置
3. 对比正常运行时的 HBM 峰值占用
4. 检查是否有显存泄漏（HBM 占用持续增长）

## 常见根因
- num_workers 过大导致 host 内存耗尽
- batch_size 未适配卡型（910A vs 910B HBM 容量不同）
- 梯度累积未释放中间激活值
