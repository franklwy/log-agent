---
trigger: ["HCCL", "AllReduce", "timeout", "集合通信", "RDMA", "RoCE"]
component: 网络/HCCL
priority: high
---
# HCCL 通信超时排查策略

## 第一步：确认超时类型
- AllReduce/AllGather timeout: 集合通信超时，通常是某个 rank 卡住
- 连接建立 timeout: RDMA 链路问题

## 第二步：定位问题 rank
1. 搜索日志中最先报错的 rank 编号
2. 检查该 rank 对应节点的 NPU 状态（是否有 aicore error）
3. 检查该节点的网络连通性（RoCE 网卡状态）

## 第三步：网络层排查
1. 确认所有节点 RoCE 网卡固件版本一致
2. 检查交换机端口是否有 CRC 错误或丢包
3. 确认 HCCL 配置的网卡接口与实际物理连接匹配

## 常见根因
- 某个 rank 的计算卡死，导致其他 rank 等待超时（非网络问题）
- RoCE 网卡固件版本不一致
- 交换机端口故障或线缆接触不良
