# AIOps 智能日志分析 Agent

> 面向华为云 / 昇腾 NPU 大模型训练场景的自主故障根因定位系统

---

## 一、项目背景与目标

大模型训练任务通常运行在多节点、多卡（8×NPU）集群上，一次训练中断可能涉及：

- **训练框架层**（MindSpore / PyTorch）：loss 异常、梯度爆炸、AllReduce 超时
- **NPU 设备层**（昇腾 910B）：HBM 溢出、aicore 错误、HCCL 通信故障
- **操作系统层**（EulerOS / Ubuntu）：OOM Kill、磁盘满、网络抖动

传统排查方式依赖人工逐文件 grep，面对 GB 级日志和跨层级因果链，效率极低。

**本项目目标**：构建一个能够自主推理、自主调用工具、自主积累经验的 AI Agent，将故障根因定位时间从小时级压缩到分钟级。

---

## 二、完整执行链路

> 以一次真实的故障排查为例，完整展示从用户导出日志到 Agent 输出根因报告的全链路数据流。
> 每个阶段标注了涉及的源码模块、函数调用、数据格式和关键设计决策。

### 场景假设

8 卡 NPU 训练任务在 step 1823 中断，用户已将相关日志收集到 `/mnt/nas/job-12345/logs/` 目录下，包含训练框架日志、NPU 设备日志和系统日志。

### Phase 0：用户侧 — 故障发生与日志收集

```
故障现场                                用户操作
──────────                              ──────────
训练进程异常退出                          1. 从训练节点收集日志
  ├─ 训练框架日志 (MindSpore/PyTorch)       cp /var/log/mindspore/* → logs/training/
  ├─ NPU 设备日志 (昇腾 910B)               cp /var/log/npu/*       → logs/npu/
  └─ 系统日志 (dmesg/syslog)                cp /var/log/syslog      → logs/system/

日志可位于文件系统的任意路径，Agent 不要求固定目录结构：
  /mnt/nas/job-12345/logs/          ← NAS 挂载
  /home/user/debug/20260228/        ← 本地目录
  /tmp/fault_dump/                  ← 临时目录
  ./demo_logs/                      ← 相对路径（自动 resolve 为绝对路径）
```

用户执行一行命令启动排查：

```bash
python main.py ask /mnt/nas/job-12345/logs/ "训练在 step 1823 挂了，帮我查一下原因"
```

### Phase 1：CLI 解析与 Agent 初始化

**涉及模块**：`main.py` → `agent/react.py`

```
main.py:main()
  │
  ├─ 解析命令行参数
  │    command = "ask"
  │    log_dir = Path("/mnt/nas/job-12345/logs/").resolve()  → 绝对路径
  │    query   = "训练在 step 1823 挂了，帮我查一下原因"
  │
  └─ cmd_ask(log_dir, query)
       │
       └─ ReActAgent.__init__(log_dir)
            │
            ├─ 注入 System Prompt（六步排查框架 + 工具使用规范）
            │    messages = [{"role": "system", "content": SYSTEM_PROMPT_TEMPLATE}]
            │
            ├─ 注册工具体系（共 12 个工具，3 层）
            │    Layer 1 原子工具 (6个):
            │      ripgrep_search / list_directory / read_file_range
            │      get_file_stats / find_time_range / query_semantic_templates
            │    Layer 2 复合 Skill (3个):
            │      recon_directory / diagnose_error_chain / timeline_correlate
            │    Layer 3 子 Agent (1个):
            │      delegate_subtask
            │    知识库工具 (3个):
            │      query_knowledge / save_pattern / save_insight
            │    → 全部转为 OpenAI function calling JSON Schema 格式
            │
            ├─ 初始化防循环护栏
            │    _call_history = []          ← 工具调用签名去重表
            │    _consecutive_empty = 0      ← 连续空结果计数器
            │
            └─ 初始化子 Agent 执行器
                 SubAgent(tools_schema, tool_registry)
```

**关键设计**：System Prompt 中编码了六步排查框架（侦察→识别→关联→钻取→验证→报告），作为 Agent 的"操作规程"，约束 LLM 按方法论推进而非自由发挥。

### Phase 2：进入 ReAct 循环 — 第 1 轮（侦察）

**涉及模块**：`agent/react.py:run()` → `gateway/llm.py:stream_chat()` → `skills/recon.py`

```
ReActAgent.run(user_query)
  │
  ├─ 构造用户消息，注入日志目录路径
  │    content = "训练在 step 1823 挂了，帮我查一下原因\n\n[日志目录: /mnt/nas/job-12345/logs/]"
  │    messages.append({"role": "user", "content": content})
  │
  └─ for round_num in range(1, 16):   ← 最多 15 轮 ReAct
       │
       ├─ compact_history(messages)     ← 检查是否需要滑动窗口压缩（阈值 24000 token）
       │
       ├─ stream_chat(messages, tools=TOOLS_SCHEMA)
       │    │
       │    ├─ 构建 LLM 请求
       │    │    model: "glm-5"
       │    │    stream: True
       │    │    thinking: {"type": "enabled", "clear_thinking": False}  ← Preserved Thinking
       │    │    tools: [12 个工具的 JSON Schema]
       │    │
       │    ├─ 流式接收 LLM 响应（实时打印到终端）
       │    │    reasoning_content → 灰色字体打印推理过程（用户可实时观察）
       │    │    content           → 白色字体打印正文
       │    │    tool_calls        → 分块拼接工具调用参数
       │    │
       │    └─ 返回 {"reasoning": "...", "content": "...", "tool_calls": [...]}
       │
       └─ 第 1 轮 LLM 决策
            │
            ├─ reasoning_content（LLM 内部推理，Preserved Thinking 保留到下一轮）:
            │    "用户报告训练在 step 1823 中断，需要先了解日志目录结构。
            │     按照排查框架第一步，应调用 recon_directory 进行目录侦察，
            │     同时查询知识库看是否有历史相似案例。"
            │
            └─ tool_calls:
                 [0] recon_directory(directory="/mnt/nas/job-12345/logs/")
                 [1] query_knowledge(keyword="step 1823 训练中断")
```

**工具执行 — recon_directory（Skill 层）**：

```
_execute_tool("recon_directory", args)
  │
  ├─ 匹配到 _SKILL_MAP → ReconSkill.run(directory)
  │
  ├─ Step 1: list_directory(directory, max_depth=3)
  │    → 递归扫描目录树，返回带缩进的树形结构
  │
  ├─ Step 2: Path(directory).rglob("*") 遍历所有文件
  │    → 过滤后缀: .log / .txt / .out / .err / .trace / .csv
  │    → 对每个文件调用 stat() 获取大小
  │    → 按文件名关键词分类:
  │        "syslog/dmesg/kern"     → 系统日志
  │        "npu/ascend/hccl/plog"  → NPU/驱动日志
  │        "mindspore/torch/rank"  → 训练框架日志
  │        其他                     → 应用日志
  │
  ├─ Step 3: 按文件大小降序排列，取 Top 10
  │
  └─ Step 4: 输出 SkillResult
       summary:  "发现 12 个日志文件，分布在 3 个类别中"
       details:  目录树 + 分类统计 + Top 10 文件列表
       evidence: ["logs/npu/device_log.log (45.2MB, NPU/驱动日志)", ...]
       next_hints: ["对最大的文件使用 ripgrep_search 搜索 ERROR/FATAL", ...]
```

**工具执行 — query_knowledge（知识库检索）**：

```
query_knowledge(keyword="step 1823 训练中断")
  │
  ├─ 搜索 patterns.json  → 关键词匹配 pattern/root_cause/tags 字段 → ≤5 条
  ├─ 搜索 insights.json  → 关键词匹配 insight/context 字段         → ≤5 条
  └─ 搜索 playbooks/*.md → 匹配 YAML front matter 的 trigger 列表  → ≤5 篇(截断1500字)
       │
       └─ 合并返回: "历史案例: ... | 排查经验: ... | 专家策略: ..."
```

**工具结果回注**：

```
对每个工具返回结果:
  │
  ├─ 防循环检查: sig = "recon_directory:{\"directory\":\"...\"}"
  │    → 记入 _call_history（下次相同调用将被跳过）
  │
  ├─ compress_tool_result(result_text)
  │    → estimate_tokens(result): 中文字符×2 + 非中文字符×0.4
  │    → 若 > 1500 token: 保留前 20 行 + 统计摘要 + 末 10 行
  │    → 若 ≤ 1500 token: 原文保留
  │
  ├─ 空结果检测: 检查是否包含 "未找到" / "未检索到"
  │    → 是: _consecutive_empty += 1（连续 3 次触发策略调整提示）
  │    → 否: _consecutive_empty = 0
  │
  └─ messages.append({"role": "tool", "tool_call_id": "...", "content": compressed})
```

### Phase 3：第 2 轮 ReAct — 识别错误模式

**涉及模块**：`agent/react.py` → `skills/error_chain.py` → `tools/ripgrep.py`

```
第 2 轮 LLM 决策（基于第 1 轮的侦察结果 + Preserved Thinking 保留的推理链）
  │
  ├─ reasoning_content:
  │    "侦察发现 NPU 设备日志最大(45.2MB)，训练框架日志和系统日志也存在。
  │     知识库命中了一条历史案例：HBM OOM + Host OOM 双重叠加。
  │     按排查框架第二步，应调用 diagnose_error_chain 进行错误链追踪，
  │     同时用语义检索查看是否有已知的 step 中断模板。"
  │
  └─ tool_calls:
       [0] diagnose_error_chain(directory="/mnt/nas/job-12345/logs/")
       [1] query_semantic_templates(query="训练 step 中断 NPU 错误")
```

**工具执行 — diagnose_error_chain（Skill 层）**：

```
ErrorChainSkill.run(directory)
  │
  ├─ Step 1: 按优先级逐类搜索（每类调用 ripgrep_search，最多 50 条/类）
  │
  │    优先级   类别          正则表达式                           命中数
  │    ──────  ──────        ──────────                          ──────
  │    P0      致命错误       FATAL|panic|core.dump|segfault      2 条
  │    P1      OOM           OOM|Out of memory|oom-kill           3 条
  │    P2      NPU/HCCL      HCCL|EE\d{4}|aicore|device.error   28 条
  │    P3      超时           timeout|timed?.out                   8 条
  │    P4      通用错误       ERROR|FAIL|Exception|Traceback      14 条
  │
  │    底层调用: ripgrep_search(directory, regex, glob_pattern="*.log")
  │    → 实际执行: rg --max-count 50 --no-heading -n "{regex}" {directory}
  │    → ripgrep 以 GB/s 速度扫描，即使 45MB 日志也在毫秒级完成
  │
  ├─ Step 2: 提取时间戳，按时间全局排序
  │    正则: \d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}
  │
  │    排序后时间线（共 55 条错误）:
  │    ┌──────────────────────────────────────────────────────────────────┐
  │    │ 02:59:30 [P2 NPU/HCCL]  device_log.log:4201  Device 3 HBM 97% │ ← 预警
  │    │ 03:00:10 [P1 OOM]       device_log.log:4358  HBM alloc failed  │ ← 首发错误
  │    │ 03:00:12 [P2 NPU/HCCL]  device_log.log:4360  HCCL AllReduce    │
  │    │                                               timeout rank 3   │ ← 连锁反应
  │    │ 03:00:15 [P1 OOM]       syslog.log:892       oom-kill pid 28451│ ← Host 侧 OOM
  │    │ 03:00:18 [P0 致命]      train.log:1823       Training aborted  │ ← 最终症状
  │    └──────────────────────────────────────────────────────────────────┘
  │
  └─ Step 3: 输出 SkillResult
       summary:  "发现 55 条错误，首发类型: OOM (03:00:10)"
       details:  错误分布统计 + 完整时间线
       evidence: ["device_log.log:4358: Device 3 HBM alloc failed", ...]
       next_hints: ["用 read_file_range 精读首发错误上下文",
                    "用 find_time_range 查看 02:59~03:01 完整日志"]
```

**工具执行 — query_semantic_templates（向量检索）**：

```
query_semantic_templates(query="训练 step 中断 NPU 错误")
  │
  ├─ 调用百炼 API 将查询文本向量化
  │    POST https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings
  │    model: text-embedding-v4 → 返回 1024 维向量
  │
  ├─ ChromaDB 余弦相似度检索
  │    collection.query(query_embeddings=[...], n_results=5)
  │
  └─ 返回 Top-K 最相似模板:
       [1] 相似度=0.847  出现 156 次
           模板: "Device <*> HBM alloc failed: requested <*>, available <*>"
           来源: device_log.log | 时间: 02:58:30 ~ 03:00:10 | 级别: ERROR×156
       [2] 相似度=0.791  出现 42 次
           模板: "HCCL AllReduce failed on rank <*>, timeout <*>ms"
           ...
```

### Phase 4：第 3 轮 ReAct — 跨文件时间关联

**涉及模块**：`agent/react.py` → `skills/timeline_correlate.py` → `tools/timeline.py`

```
第 3 轮 LLM 决策（Preserved Thinking 保留了前 2 轮完整推理链）
  │
  ├─ reasoning_content:
  │    "错误链追踪已定位首发错误为 03:00:10 的 HBM alloc failed。
  │     但需要跨文件对齐时间线，确认 NPU 日志、训练日志、系统日志
  │     在 02:59~03:01 这个窗口内的事件因果关系。
  │     按排查框架第三步，调用 timeline_correlate。"
  │
  └─ tool_calls:
       [0] timeline_correlate(
             file_paths=[
               "/mnt/nas/job-12345/logs/training/mindspore_train.log",
               "/mnt/nas/job-12345/logs/npu/device_log.log",
               "/mnt/nas/job-12345/logs/system/syslog.log"
             ],
             start_time="2026-02-28 02:59:00",
             end_time="2026-02-28 03:01:00"
           )
```

**工具执行 — timeline_correlate（Skill 层）**：

```
TimelineCorrelateSkill.run(file_paths, start_time, end_time)
  │
  ├─ Step 1: 逐文件调用 find_time_range 原子工具提取时间窗口内日志
  │    find_time_range("mindspore_train.log", "02:59:00", "03:01:00") → 5 条
  │    find_time_range("device_log.log",      "02:59:00", "03:01:00") → 8 条
  │    find_time_range("syslog.log",          "02:59:00", "03:01:00") → 6 条
  │    每个文件最多提取 80 行，防止结果过长
  │
  ├─ Step 2: 提取每行时间戳，按时间全局排序合并
  │
  │    合并时间线（19 条，跨 3 个组件）:
  │    ┌────────────────────────────────────────────────────────────────────────┐
  │    │ 02:59:30 [device_log.log]        Device 3 HBM usage: 31.2GB/32GB(97%)│
  │    │ 02:59:45 [device_log.log]        Device 3 HBM usage: 31.8GB/32GB(99%)│
  │    │ 02:59:50 [mindspore_train.log]   DataLoader worker 28 mem usage high │
  │    │ 03:00:02 [syslog.log]            Memory pressure, reclaiming pages   │
  │    │ 03:00:10 [device_log.log]        Device 3 HBM alloc failed           │ ← 根因
  │    │ 03:00:10 [device_log.log]        aicore error EE9999 on device 3     │
  │    │ 03:00:12 [mindspore_train.log]   HCCL AllReduce failed on rank 3     │ ← 连锁
  │    │ 03:00:12 [device_log.log]        HCCL timeout: rank 3 no response    │
  │    │ 03:00:15 [syslog.log]            Out of memory: Kill process 28451   │ ← 连锁
  │    │ 03:00:15 [syslog.log]            Killed process 28451 (python3)      │
  │    │ 03:00:18 [mindspore_train.log]   Training aborted at step 1823       │ ← 最终
  │    └────────────────────────────────────────────────────────────────────────┘
  │
  │    来源标签对齐到 30 字符宽度，便于视觉区分不同组件
  │    合并后最多展示 60 条，证据列表取前 10 条
  │
  └─ Step 3: 输出 SkillResult
       summary:  "3 个文件在 02:59:00~03:01:00 窗口内共 19 条事件，因果链清晰"
       details:  完整合并时间线
       evidence: [前 10 条关键事件，含 文件名:行号]
       next_hints: ["精读 device_log.log:4358 前后 50 行确认 HBM 分配细节"]
```

### Phase 5：第 4 轮 ReAct — 钻取关键上下文

**涉及模块**：`agent/react.py` → `tools/filesystem.py:read_file_range()` → `tools/ripgrep.py`

```
第 4 轮 LLM 决策
  │
  ├─ reasoning_content:
  │    "时间线已清晰：02:59:30 HBM 逼近上限 → 03:00:10 HBM 分配失败 → HCCL 超时 → Host OOM Kill。
  │     需要精读首发错误 device_log.log:4358 的上下文，确认 HBM 分配失败的具体参数
  │     （requested 多少、available 多少），以及是否有 batch_size/recompute 相关配置信息。
  │     同时在训练日志中搜索 batch_size 和 recompute 配置。"
  │
  └─ tool_calls:
       [0] read_file_range(
             file_path="/mnt/nas/job-12345/logs/npu/device_log.log",
             start_line=4308, end_line=4408    ← 首发错误前后各 50 行
           )
       [1] ripgrep_search(
             directory="/mnt/nas/job-12345/logs/",
             regex="batch_size|recompute|num_workers",
             glob_pattern="*.log"
           )
```

**工具执行 — read_file_range（原子工具层）**：

```
read_file_range(file_path, start_line=4308, end_line=4408)
  │
  ├─ 打开文件，定位到第 4308 行，读取 100 行
  │    → 不加载全文件到内存，逐行跳过到目标行号
  │
  └─ 返回带行号的日志片段:
       4308: 2026-02-28 02:59:28 [INFO] Device 3 HBM usage: 30.5GB/32GB (95%)
       4309: 2026-02-28 02:59:30 [WARN] Device 3 HBM usage: 31.2GB/32GB (97%)
       ...
       4358: 2026-02-28 03:00:10 [ERROR] Device 3 HBM memory alloc failed:
                requested 2.1GB, available 0.8GB, total 32GB
       4359: 2026-02-28 03:00:10 [ERROR] Allocation context: forward pass,
                operator=MatMul, shape=[128, 4096, 4096]
       4360: 2026-02-28 03:00:10 [ERROR] aicore error EE9999 on device 3
       ...
```

**工具执行 — ripgrep_search（原子工具层）**：

```
ripgrep_search(directory, regex="batch_size|recompute|num_workers")
  │
  ├─ 实际执行: rg --max-count 50 --no-heading -n "batch_size|recompute|num_workers" \
  │             --glob "*.log" /mnt/nas/job-12345/logs/
  │
  └─ 返回命中行:
       training/mindspore_train.log:15: Config: batch_size=128, micro_batch=32
       training/mindspore_train.log:16: Config: recompute=False
       training/mindspore_train.log:17: Config: num_workers=32, prefetch_factor=4
       training/mindspore_train.log:18: Config: optimizer=AdamW, fp16=True
```

**结果压缩与回注**：

```
read_file_range 返回 100 行 → estimate_tokens() ≈ 1200 token → 未超阈值，原文保留
ripgrep_search 返回 4 行   → estimate_tokens() ≈ 80 token   → 原文保留

两个结果均追加到 messages:
  messages.append({"role": "tool", "tool_call_id": "call_001", "content": "4308: ..."})
  messages.append({"role": "tool", "tool_call_id": "call_002", "content": "training/..."})
```

### Phase 6：第 5 轮 ReAct — 子 Agent 验证假设

**涉及模块**：`agent/react.py` → `agent/subagent.py` → `gateway/llm.py`

```
第 5 轮 LLM 决策
  │
  ├─ reasoning_content:
  │    "钻取结果已明确：batch_size=128 导致单次 MatMul 算子需要 2.1GB HBM，
  │     而 Device 3 仅剩 0.8GB 可用。recompute=False 意味着所有中间激活值
  │     都驻留在 HBM 中。同时 num_workers=32 在 Host 侧消耗大量内存。
  │     需要验证：1) 其他 Device 是否也接近 HBM 上限；
  │     2) Host OOM Kill 的进程是否就是训练进程。
  │     派出子 Agent 在独立上下文中并行验证这两个假设。"
  │
  └─ tool_calls:
       [0] delegate_subtask(
             task="在 /mnt/nas/job-12345/logs/npu/device_log.log 中搜索
                   02:59:00~03:00:10 时间段内所有 Device 的 HBM usage，
                   确认是否只有 Device 3 接近上限，还是多个 Device 都有压力"
           )
       [1] delegate_subtask(
             task="在 /mnt/nas/job-12345/logs/system/syslog.log 中搜索
                   oom-kill 记录，确认被 Kill 的 pid 28451 对应的进程名和内存用量"
           )
```

**子 Agent 执行流程（以第一个子任务为例）**：

```
SubAgent.run(task)
  │
  ├─ 创建独立消息列表（不共享主 Agent 的 messages）
  │    messages = [
  │      {"role": "system", "content": _SUB_SYSTEM},   ← 精简版 system prompt
  │      {"role": "user",   "content": task}
  │    ]
  │
  ├─ 子 Agent 第 1 轮:
  │    stream_chat(messages, tools) → LLM 决策:
  │      tool_calls: [find_time_range("device_log.log", "02:59:00", "03:00:10")]
  │    执行工具 → 返回结果（超过 2000 字符则截断）
  │
  ├─ 子 Agent 第 2 轮:
  │    stream_chat(messages, tools) → LLM 得出结论（无 tool_calls）:
  │      "发现摘要：Device 0-7 中，Device 3 HBM 最高(97%)，Device 5 次高(89%)，
  │       其余 Device 均在 70% 以下。仅 Device 3 触发了 alloc failed。
  │       关键证据：device_log.log:4201 Device 3 HBM 97%
  │                 device_log.log:4195 Device 5 HBM 89%"
  │
  └─ 返回摘要文本给主 Agent（注入主 Agent 的 messages 作为 tool 结果）
       最多 3 轮，结果截断 2000 字符，防止污染主上下文
```

**关键设计**：子 Agent 拥有完全独立的 `messages` 列表和推理上下文，其工具调用结果不会膨胀主 Agent 的上下文窗口。主 Agent 只接收一段精炼的摘要文本。

### Phase 7：第 6 轮 ReAct — 生成报告与知识持久化

**涉及模块**：`agent/react.py` → `gateway/llm.py` → `knowledge/manager.py`

```
第 6 轮 LLM 决策
  │
  ├─ reasoning_content:
  │    "所有证据已充分：
  │     1) 根因：batch_size=128 + recompute=False 导致 Device 3 HBM 耗尽
  │     2) 连锁：HBM alloc failed → HCCL AllReduce timeout → Host OOM Kill
  │     3) 验证：仅 Device 3 触发 OOM，Host 侧被 Kill 的正是训练进程
  │     按排查框架第六步，输出结构化报告并保存到知识库。"
  │
  ├─ tool_calls（知识持久化）:
  │    [0] save_pattern(
  │          pattern="Device HBM alloc failed + HCCL timeout + Host OOM Kill，训练 step 中断",
  │          root_cause="batch_size=128 导致 HBM 逼近上限(97%)，recompute=False 使中间激活值
  │                      全部驻留 HBM，同时 num_workers=32 耗尽 Host 内存",
  │          fix="batch_size 降到 64，开启 recompute=True，num_workers 降到 8",
  │          tags=["OOM", "HBM", "NPU", "HCCL", "MindSpore"]
  │        )
  │    [1] save_insight(
  │          insight="HCCL AllReduce timeout 不一定是网络问题，优先检查是否有某个 rank
  │                   的 Device HBM OOM 导致计算卡死，进而阻塞集合通信",
  │          context="排查 NPU 训练中断，HCCL timeout 为 HBM OOM 的连锁反应"
  │        )
  │
  └─ content（最终报告，流式输出到终端）:
       见下方「输出报告格式」
```

**知识持久化执行**：

```
save_pattern(pattern, root_cause, fix, tags)
  │
  ├─ 读取 knowledge/patterns.json
  ├─ 追加新条目（附 created_at 时间戳）
  └─ 写回文件 → 下次排查时 query_knowledge 可命中此案例

save_insight(insight, context)
  │
  ├─ 读取 knowledge/insights.json
  ├─ 追加新条目（附 created_at 时间戳）
  └─ 写回文件 → Agent "越用越聪明"的经验闭环
```

### Phase 8：输出报告 — 用户接收结构化根因分析

**涉及模块**：`gateway/llm.py:stream_chat()` → `utils/console.py`

LLM 在第 6 轮生成最终报告时不再发起 tool_calls，`ReActAgent.run()` 检测到 `tool_calls` 为空，判定 Agent 已得出结论，退出 ReAct 循环。

```
ReActAgent.run() 退出条件:
  if not result["tool_calls"]:       ← 无工具调用 = Agent 已完成推理
      console.rule("分析完成")
      return result["content"]       ← 返回最终报告文本
```

**输出报告格式**（流式打印到终端，用户实时可见）：

```
## 故障概述
训练任务在 step 1823 中断，根因为 Device 3 HBM 内存耗尽引发的级联故障。

## 故障时间线
| 时间 | 组件 | 事件 | 证据 |
|------|------|------|------|
| 02:59:30 | NPU Device 3 | HBM 使用率达 97% (31.2/32GB) | device_log.log:4201 |
| 02:59:45 | NPU Device 3 | HBM 使用率达 99% (31.8/32GB) | device_log.log:4215 |
| 03:00:10 | NPU Device 3 | HBM 分配失败: 需 2.1GB，仅剩 0.8GB | device_log.log:4358 |
| 03:00:10 | NPU Device 3 | aicore error EE9999 | device_log.log:4360 |
| 03:00:12 | HCCL | AllReduce timeout on rank 3 | train.log:5012 |
| 03:00:15 | Host OS | OOM Kill pid 28451 (python3) | syslog.log:892 |
| 03:00:18 | MindSpore | Training aborted at step 1823 | train.log:5018 |

## 根因分析
- **直接原因**: Device 3 HBM 内存分配失败（requested 2.1GB, available 0.8GB）
- **根本原因**: batch_size=128 配合 recompute=False，导致前向传播中间激活值
  全部驻留 HBM，MatMul 算子 [128,4096,4096] 的内存需求超出剩余空间
- **加剧因素**: num_workers=32 在 Host 侧消耗大量内存，触发 OS 级 OOM Kill

## 影响范围
- Device 3 HBM OOM → rank 3 计算中断 → HCCL 集合通信超时 → 全部 8 卡训练终止
- 仅 Device 3 触发 OOM，其余 Device HBM 使用率 70%~89%

## 修复建议
1. batch_size 从 128 降至 64（HBM 占用预计降低 ~40%）
2. 开启 recompute=True（用计算换内存，HBM 占用进一步降低 ~30%）
3. num_workers 从 32 降至 8，prefetch_factor 从 4 降至 2（缓解 Host 内存压力）
4. 长期建议：配置 HBM 使用率监控告警（阈值 90%），提前预警
```

### 贯穿全链路：上下文管理与防护机制

**涉及模块**：`agent/context.py` + `agent/react.py:_process_tool_calls()`

以下机制在每一轮 ReAct 循环中持续运行，确保 Agent 在长链路排查中不会崩溃或陷入死循环：

**① 工具结果即时压缩**（每次工具返回后触发）

```
compress_tool_result(result_text)
  │
  ├─ estimate_tokens(result): 中文字符×2 + 非中文字符×0.4
  │
  ├─ ≤ 1500 token → 原文保留
  │
  └─ > 1500 token → 压缩:
       保留前 20 行（通常包含首发错误）
       + "... 省略 N 行（其中 ERROR: X, WARN: Y）..."
       + 保留末 10 行（通常包含最终状态）
       → 压缩后约 500 token，关键信息无损
```

**② 滑动窗口历史压缩**（每轮 LLM 调用前触发）

```
compact_history(messages)
  │
  ├─ 估算总 token: sum(estimate_tokens(msg.content) for msg in messages)
  │
  ├─ ≤ 24000 token → 不压缩
  │
  └─ > 24000 token → 滑动窗口:
       messages[0]  (system prompt)     → 永远保留原文
       messages[1:-6] (早期轮次)        → tool 消息压缩为单行:
                                           "[已压缩] Device 3 HBM... (共300行, 23处错误)"
       messages[-6:] (最近 6 条)        → 保留原文（当前推理需要）
```

**③ 三重防循环护栏**（每次工具调用时检查）

```
护栏 1: 工具调用去重
  sig = f"{name}:{arguments_json}"
  if sig in _call_history → 跳过，提示 Agent 换参数
  else → 记入 _call_history

护栏 2: 连续空结果检测
  工具返回包含 "未找到"/"未检索到" → _consecutive_empty += 1
  连续 ≥ 3 次 → 注入提示: "建议换用更宽泛的正则、检查目录路径、
                            或用 list_directory 确认文件是否存在"
  命中结果 → _consecutive_empty = 0

护栏 3: 最大轮次限制
  主 Agent: 15 轮上限 (config.MAX_REACT_ROUNDS)
  子 Agent: 3 轮上限 (SubAgent.MAX_ROUNDS)
  超限 → 强制终止，返回当前已有结论
```

**④ Preserved Thinking 跨轮次推理连贯性**

```
每轮 LLM 返回的 reasoning_content 作为 assistant 消息的一部分保存:
  msg["reasoning_content"] = result["reasoning"]

下一轮 LLM 调用时，历史消息中包含之前所有轮次的 reasoning_content，
LLM 可以"回忆"之前的推理过程，保持分析的连贯性。

关键参数: clear_thinking = False（不清除历史推理链）
```

### 全链路总览

```
用户                          Agent 内部                                    外部服务
────                          ──────────                                    ────────

导出日志到任意路径
       │
       ▼
python main.py ask            main.py 解析参数
  /path/to/logs                  │
  "故障描述"                      ▼
                              ReActAgent.__init__()
                                注入 System Prompt (六步框架)
                                注册 12 个工具 (3层)
                                初始化护栏 + 子Agent
                                  │
                              ┌───▼──── ReAct 循环 (最多15轮) ────────┐
                              │                                        │
                              │  compact_history() ← 滑动窗口压缩      │
                              │       │                                │
                              │  stream_chat(messages, tools) ────────────→ 智谱 GLM-5 API
                              │       │                        ←──────────  流式返回
                              │       │  (实时打印 reasoning + content)  │  reasoning_content
                              │       ▼                                │  content
                              │  有 tool_calls?                        │  tool_calls
                              │    │                                   │
                              │    ├─ 否 → 退出循环，返回最终报告       │
                              │    │                                   │
                              │    └─ 是 → 执行工具                    │
                              │         │                              │
                              │         ├─ 去重检查 (_call_history)     │
                              │         ├─ 分发: Skill / 原子工具 /     │
                              │         │        子Agent / 知识库       │
                              │         ├─ compress_tool_result()       │
                              │         ├─ 空结果检测                   │
                              │         └─ 追加到 messages              │
                              │              │                         │
                              │              └─── 回到循环顶部 ────────┘
                              │
                              │  典型轮次分配:
                              │    Round 1: 侦察 (recon_directory + query_knowledge)
                              │    Round 2: 识别 (diagnose_error_chain + semantic_search)
                              │    Round 3: 关联 (timeline_correlate)
                              │    Round 4: 钻取 (read_file_range + ripgrep_search)
                              │    Round 5: 验证 (delegate_subtask × 2)
                              │    Round 6: 报告 (save_pattern + save_insight + 输出)
                              └────────────────────────────────────────┘
                                  │
                                  ▼
                              返回结构化根因报告
       │                          │
       ▼                          ▼
用户阅读报告                  知识库更新
  · 故障概述                    patterns.json ← 新增故障模式
  · 时间线                      insights.json ← 新增排查经验
  · 根因(附证据)                → 下次相似故障可直接命中
  · 修复建议
```

### 关键数据流指标

| 指标 | 典型值 | 说明 |
|------|--------|------|
| ReAct 总轮次 | 5~8 轮 | 简单故障 3~4 轮，复杂跨组件故障 8~10 轮 |
| 工具调用总次数 | 10~15 次 | 含 Skill 内部的原子工具调用 |
| LLM API 调用次数 | 5~8 次（主）+ 2~4 次（子Agent） | 每轮 ReAct = 1 次 API 调用 |
| 单次 ripgrep 扫描耗时 | < 100ms | 45MB 日志文件，GB/s 级扫描速度 |
| 上下文窗口峰值 | ~20000 token | 压缩机制确保不超过 24000 阈值 |
| 端到端耗时 | 1~3 分钟 | 主要耗时在 LLM 推理（每轮 10~20s） |
| 知识库命中率 | 首次 0%，积累后 60%+ | 相似故障复现时可跳过部分探索步骤 |

---

## 三、系统架构

### 3.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        用户交互层 (CLI)                          │
│              ask（单次提问）/ chat（多轮对话）/ index（离线索引）     │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                     ReAct Agent 核心引擎                         │
│                                                                 │
│  ┌─────────┐    ┌──────────┐    ┌──────────┐    ┌───────────┐  │
│  │ Thinking │───▶│ Action   │───▶│ Observe  │───▶│ Conclude  │  │
│  │ (推理)   │    │ (工具调用)│    │ (结果观察)│    │ (输出报告) │  │
│  └─────────┘    └──────────┘    └──────────┘    └───────────┘  │
│       │              │                                          │
│       │    ┌─────────▼──────────────────────────────┐          │
│       │    │         三层工具体系                      │          │
│       │    │                                         │          │
│       │    │  Layer 1: 原子工具 (Tools)               │          │
│       │    │    ripgrep_search · read_file_range     │          │
│       │    │    list_directory · get_file_stats      │          │
│       │    │    find_time_range · semantic_templates  │          │
│       │    │                                         │          │
│       │    │  Layer 2: 复合技能 (Skills)              │          │
│       │    │    recon_directory · diagnose_error_chain│          │
│       │    │    timeline_correlate                    │          │
│       │    │                                         │          │
│       │    │  Layer 3: 子Agent委派 (SubAgent)         │          │
│       │    │    delegate_subtask (独立上下文)          │          │
│       │    └─────────────────────────────────────────┘          │
│       │                                                         │
│  ┌────▼────────────────────────────────────────────────────┐   │
│  │              上下文窗口管理 (Context Manager)              │   │
│  │   工具结果压缩 · 滑动窗口 · Token 估算 · 防循环护栏        │   │
│  └─────────────────────────────────────────────────────────┘   │
└──────────────────────────────┬──────────────────────────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                    │
┌─────────▼────────┐ ┌────────▼────────┐ ┌────────▼────────┐
│   LLM Gateway    │ │  向量索引引擎    │ │   知识库系统     │
│  (智谱 GLM-5)    │ │  (百炼 Embedding │ │                 │
│                  │ │   + ChromaDB)   │ │  patterns.json  │
│ · 流式输出       │ │                 │ │  insights.json  │
│ · Preserved      │ │ · Drain3 模板   │ │  playbooks/*.md │
│   Thinking       │ │   挖掘          │ │                 │
│ · Function       │ │ · 1024维向量    │ │ · 按需检索      │
│   Calling        │ │ · 余弦相似度    │ │ · 自动积累      │
└──────────────────┘ └─────────────────┘ └─────────────────┘
```

### 3.2 技术方案流程图（ReAct 循环完整执行链路）

以下流程图展示了从用户输入到最终报告输出的完整技术执行链路，涵盖 Phase 1-7 的所有关键环节：

```mermaid
graph TD
    %% 定义样式
    classDef user fill:#fff2cc,stroke:#d6b656,stroke-width:2px,color:black
    classDef agent fill:#c2e0ff,stroke:#333,stroke-width:2px,color:black
    classDef llm fill:#d5e8d4,stroke:#82b366,stroke-width:2px,color:black
    classDef tool fill:#e1d5e7,stroke:#9673a6,stroke-width:2px,color:black
    classDef storage fill:#f8cecc,stroke:#b85450,stroke-width:2px,color:black
    classDef decision fill:#fff,stroke:#333,stroke-width:2px,color:black
    classDef guard fill:#ffe6cc,stroke:#d79b00,stroke-width:2px,color:black

    %% === Phase 1: 用户输入与 Agent 初始化 ===
    User([用户 User]):::user -->|1. 提出问题| CLI[CLI 入口<br/>main.py]:::agent
    CLI -->|解析参数| Init[Agent 初始化<br/>ReActAgent.__init__]:::agent
    Init -->|注入| SysPrompt[System Prompt<br/>六步排查框架]:::agent
    Init -->|注册| ToolsReg[工具注册<br/>12个工具/3层架构]:::tool
    Init -->|初始化| Guard[防护机制<br/>去重/空结果/轮次限制]:::guard

    %% === Phase 2: 进入 ReAct 循环 ===
    SysPrompt --> LoopStart{ReAct 循环<br/>Round 1~15}
    ToolsReg --> LoopStart
    Guard --> LoopStart

    %% === ReAct 循环内部 ===
    subgraph ReActLoop [ReAct 循环核心]
        direction TB
        LoopStart -->|每轮开始| CompactHist[滑动窗口压缩<br/>compact_history]:::guard
        CompactHist -->|消息历史| StreamLLM[流式调用 LLM<br/>stream_chat]:::llm
        
        StreamLLM -->|返回| Reasoning[reasoning_content<br/>Preserved Thinking]:::llm
        StreamLLM -->|返回| Content[content<br/>正文内容]:::llm
        StreamLLM -->|返回| ToolCalls{tool_calls?<br/>有无工具调用}:::decision
        
        %% 无工具调用 = 分析完成
        ToolCalls -->|否| Done([分析完成<br/>输出报告]):::agent
        
        %% 有工具调用 = 执行工具
        ToolCalls -->|是| Dedup{去重检查<br/>call_history}:::guard
        Dedup -->|重复| SkipCall[跳过并提示]:::guard
        Dedup -->|不重复| Dispatch[工具分发]:::tool
        SkipCall --> AppendMsg
        
        %% 工具分发到不同层级
        subgraph ToolDispatch [三层工具体系]
            direction LR
            Dispatch --> Layer1[Layer 1: 原子工具<br/>ripgrep/read_file/<br/>list_dir/find_time]:::tool
            Dispatch --> Layer2[Layer 2: 复合Skill<br/>recon/error_chain/<br/>timeline_correlate]:::tool
            Dispatch --> Layer3[Layer 3: 子Agent<br/>delegate_subtask]:::agent
        end
        
        %% 工具执行
        Layer1 --> ExecTool[执行工具]:::tool
        Layer2 --> ExecSkill[执行Skill]:::tool
        Layer3 --> ExecSub[执行子Agent<br/>独立上下文/最多3轮]:::agent
        
        ExecTool --> ToolResult[工具返回结果]:::tool
        ExecSkill --> SkillResult[SkillResult<br/>summary/details/evidence]:::tool
        ExecSub --> SubResult[子Agent摘要<br/>截断2000字符]:::agent
        
        %% 结果处理
        ToolResult --> Compress[结果压缩<br/>compress_tool_result]:::guard
        SkillResult --> Compress
        SubResult --> Compress
        
        Compress --> EmptyCheck{空结果检测<br/>未找到?}:::guard
        EmptyCheck -->|是| EmptyCount[consecutive_empty += 1]:::guard
        EmptyCheck -->|否| ResetCount[consecutive_empty = 0]:::guard
        EmptyCount -->|连续≥3次| HintInject[注入策略调整提示]:::guard
        EmptyCount -->|<3次| AppendMsg
        ResetCount --> AppendMsg
        HintInject --> AppendMsg
        
        AppendMsg[追加到 messages<br/>tool message]:::agent
        AppendMsg -->|回到循环顶部| LoopStart
    end

    %% === 六步排查框架的典型执行路径 ===
    subgraph SixStepFramework [六步排查框架典型执行]
        direction TB
        Step1[Step 1: 侦察 Recon<br/>recon_directory + query_knowledge]:::tool
        Step2[Step 2: 识别 Identify<br/>diagnose_error_chain + semantic_search]:::tool
        Step3[Step 3: 关联 Correlate<br/>timeline_correlate]:::tool
        Step4[Step 4: 钻取 Drill Down<br/>read_file_range + ripgrep]:::tool
        Step5[Step 5: 验证 Verify<br/>delegate_subtask]:::agent
        Step6[Step 6: 报告 Report<br/>save_pattern + save_insight]:::storage
        
        Step1 --> Step2 --> Step3 --> Step4 --> Step5 --> Step6
    end

    LoopStart -.->|典型路径| Step1

    %% === Phase 7: 报告生成与知识持久化 ===
    Done --> Report[结构化根因报告]:::agent
    Report -->|输出| User
    
    Step6 -->|保存| KnowledgeDB[(知识库<br/>patterns.json<br/>insights.json)]:::storage
    KnowledgeDB -->|下次检索命中| QueryKnowledge[query_knowledge]:::tool
    QueryKnowledge -.->|按需检索| Step1

    %% 外部服务
    subgraph ExternalServices [外部服务]
        GLMAPI[智谱 GLM-5 API<br/>核心推理]:::llm
        BailianAPI[阿里百炼 API<br/>Embedding 向量化]:::llm
        ChromaDB[(ChromaDB<br/>向量数据库)]:::storage
    end
    
    StreamLLM --> GLMAPI
    Layer1 -->|semantic_templates| BailianAPI
    BailianAPI --> ChromaDB
    ChromaDB -->|语义检索| Layer1

    %% 样式应用
    class User user
    class CLI,Init,SysPrompt,ToolsReg,LoopStart,Done,Report,AppendMsg agent
    class StreamLLM,Reasoning,Content,GLMAPI,BailianAPI llm
    class ToolsReg,Dispatch,Layer1,Layer2,Layer3,ExecTool,ExecSkill,ToolResult,SkillResult,SubResult,Step1,Step2,Step3,Step4,QueryKnowledge tool
    class CompactHist,Dedup,Compress,EmptyCheck,EmptyCount,ResetCount,HintConnect,Guard guard
    class KnowledgeDB,ChromaDB,Step6 storage
    class ToolCalls,EmptyCheck decision
```

### 3.3 核心模块说明

| 模块 | 路径 | 职责 |
|------|------|------|
| CLI 入口 | `main.py` | 提供 index / ask / chat 三种运行模式 |
| ReAct 引擎 | `agent/react.py` | 核心推理循环，编排工具调用与结论生成 |
| 子 Agent | `agent/subagent.py` | 独立上下文的探索性子任务执行器 |
| 上下文管理 | `agent/context.py` | 工具结果压缩、滑动窗口、Token 估算 |
| LLM 网关 | `gateway/llm.py` | 智谱 GLM 流式调用，支持 Preserved Thinking |
| 原子工具集 | `tools/*.py` | ripgrep 搜索、文件操作、时间过滤、语义检索 |
| 复合技能集 | `skills/*.py` | 目录侦察、错误链追踪、跨文件时间关联 |
| 日志解析器 | `indexer/log_parser.py` | Drain3 模板挖掘，附带丰富元数据 |
| 向量索引器 | `indexer/embedder.py` | 批量向量化 + ChromaDB 持久化存储 |
| 知识库管理 | `knowledge/manager.py` | 三类知识源的统一存储与按需检索 |
| 专家策略卡 | `knowledge/playbooks/*.md` | 人类专家维护的排查策略（Markdown + YAML） |

---

## 四、核心设计理念

### 4.1 ReAct 推理范式

本系统采用 **ReAct（Reasoning + Acting）** 范式作为 Agent 核心引擎，这是当前学术界和工业界公认的最适合工具增强型 LLM Agent 的推理框架。

**工作原理**：Agent 在每一轮中先进行推理（Thinking），决定下一步行动（Action），执行工具后观察结果（Observation），再进入下一轮推理，直到得出最终结论。

```
用户提问: "训练在 step 1823 挂了，帮我查一下原因"
    │
    ▼
┌─ 第1轮 ──────────────────────────────────────────────┐
│ Thinking: 需要先了解日志目录结构                        │
│ Action:   recon_directory(directory="/var/log/train")  │
│ Observe:  发现3类日志文件，NPU日志最大                   │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌─ 第2轮 ──────────────────────────────────────────────┐
│ Thinking: 先搜索错误模式，同时查知识库有无历史案例        │
│ Action:   diagnose_error_chain + query_knowledge       │
│ Observe:  发现 HBM OOM → HCCL timeout 因果链           │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌─ 第3轮 ──────────────────────────────────────────────┐
│ Thinking: 需要跨文件关联确认时间线                       │
│ Action:   timeline_correlate(3个日志文件)               │
│ Observe:  Device 3 HBM 97% → alloc fail → HCCL 断连   │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌─ 第4轮 ──────────────────────────────────────────────┐
│ Thinking: 根因已明确，输出报告并保存到知识库              │
│ Action:   save_pattern(...)                            │
│ Conclude: 输出结构化根因分析报告                         │
└──────────────────────────────────────────────────────┘
```

### 4.2 三层工具体系（Tools → Skills → SubAgent）

区别于业界常见的"扁平工具列表"设计，本系统创新性地引入了三层工具抽象：

```
抽象层级          粒度        上下文        典型场景
─────────────────────────────────────────────────────────
Layer 1: Tools    单步操作    共享主上下文    grep 一个正则、读取 50 行
Layer 2: Skills   多步编排    共享主上下文    一键完成目录侦察+分类+报告
Layer 3: SubAgent 独立任务    独立子上下文    并行验证假设、探索分支线索
```

**设计动机**：

- **Layer 1 — 原子工具**：提供最细粒度的操作能力，Agent 可以精确控制每一步。适合需要灵活组合的场景。
- **Layer 2 — 复合技能**：将高频的多步操作预编排为一次调用，减少 LLM 推理轮次（从 3-4 轮压缩到 1 轮），显著降低 Token 消耗和延迟。
- **Layer 3 — 子 Agent 委派**：当主 Agent 需要探索性验证时，派出独立子 Agent 在隔离上下文中执行，避免污染主推理链。子 Agent 最多 3 轮，只返回摘要。

### 4.3 知识库系统：人机协同的经验闭环

知识库采用"三源分治、统一检索、按需注入"的设计，兼顾 Agent 自动积累与人类专家维护：

```
知识源              格式              维护者          用途
──────────────────────────────────────────────────────────────
patterns.json      结构化 JSON       Agent 自动写入   已确认的故障模式（模式→根因→修复）
insights.json      结构化 JSON       Agent 自动写入   排查过程中的通用经验
playbooks/*.md     Markdown+YAML     人类专家维护     结构化排查策略卡片
```

**关键设计决策**：

- **按需检索，不注入 Prompt**：知识库内容不会在启动时全量注入系统提示词，而是 Agent 在排查过程中主动调用 `query_knowledge` 按关键词检索。这避免了 Prompt 膨胀导致的推理质量下降。
- **存储路径显式分离**：JSON 文件供 Agent 程序化读写，Markdown 文件供人类专家用编辑器直接维护，各取所长。
- **自动积累闭环**：Agent 每次确认根因后自动调用 `save_pattern` 保存，下次遇到相似故障时可直接命中历史案例，实现"越用越聪明"。

### 4.4 Preserved Thinking：保留推理链的深度思考

本系统利用智谱 GLM-5 的 **Preserved Thinking** 能力（`clear_thinking: False`），在多轮对话中保留 LLM 的完整推理链。

**传统模式**：每轮对话后 LLM 的内部推理过程被丢弃，下一轮需要重新理解上下文。

**Preserved Thinking 模式**：`reasoning_content` 作为 `assistant` 消息的一部分回传，LLM 在后续轮次中可以"回忆"之前的推理过程，保持分析的连贯性和深度。

这对于需要 5-10 轮迭代的复杂故障排查尤为关键——Agent 不会在第 6 轮忘记第 2 轮的关键发现。

### 4.5 上下文窗口管理：对抗 Token 爆炸

多轮工具调用场景下，消息历史会快速膨胀（ripgrep 单次返回可达数百行）。系统采用双层压缩策略：

| 策略 | 触发条件 | 处理方式 |
|------|---------|---------|
| 工具结果压缩 | 单次结果 > 1500 Token | 保留头 20 行 + 尾 10 行 + 中间统计摘要 |
| 滑动窗口压缩 | 总历史 > 24000 Token | 保留 system + 最近 6 条原文，早期 tool 消息压缩为单行 |

同时内置两道防循环护栏：
- **工具调用去重**：检测到相同签名（函数名+参数）的重复调用时自动跳过
- **连续空结果检测**：连续 3 次未找到结果时注入提示，引导 Agent 调整策略

---

## 五、与业界先进 Agent 的架构对比

### 5.1 对标对象

本系统的架构设计对标了当前业界最先进的 AI Agent 系统：

- **Claude Code**（Anthropic）：业界公认最强的代码 Agent，采用 ReAct 循环 + 分层工具体系 + 子 Agent 委派架构
- **OpenHands**（原 OpenDevin）：开源社区最活跃的软件工程 Agent 平台，SWE-Bench 排行榜领先
- **SWE-Agent**（Princeton NLP）：学术界影响力最大的 Agent 框架，提出了 Agent-Computer Interface（ACI）范式

### 5.2 核心架构能力对比矩阵

| 架构能力 | Claude Code | OpenHands | SWE-Agent | 本系统 |
|---------|------------|-----------|-----------|--------|
| **推理范式** | ReAct 循环 | ReAct + CodeAct | ReAct 循环 | ReAct 循环 |
| **工具调用协议** | Function Calling | Function Calling | ACI 自定义动作 | Function Calling |
| **分层工具体系** | Tools + Skills + SubAgent | Actions + Runtime | 扁平动作空间 | Tools + Skills + SubAgent |
| **子 Agent 委派** | 独立上下文子 Agent | Micro-Agent | 无 | 独立上下文子 Agent |
| **上下文压缩** | 自动摘要压缩 | 观察窗口截断 | 观察窗口截断 | 双层压缩（结果+滑动窗口） |
| **流式推理输出** | 流式 + Thinking | 非流式 | 非流式 | 流式 + Preserved Thinking |
| **知识持久化** | Memory 文件 | 无内置 | 无内置 | 三源知识库（JSON+JSON+MD） |
| **防循环护栏** | 内置 | 最大步数限制 | 最大步数限制 | 去重 + 空结果检测 + 轮次限制 |
| **领域专用 Skill** | 通用 Skill | 无预置 | 无预置 | 日志排查专用 Skill |

### 5.3 与 Claude Code 的架构同源性分析

Claude Code 是 Anthropic 推出的业界标杆级 AI Agent，本系统在架构设计上与其高度同源：

#### 同源能力 1：ReAct 推理循环

```
Claude Code:  User → [Think → Tool Call → Observe] × N → Response
本系统:       User → [Think → Tool Call → Observe] × N → Report
```

两者均采用 ReAct 范式驱动 Agent 自主决策。LLM 在每轮中自主选择调用哪个工具、传入什么参数，根据工具返回结果决定下一步行动，直到得出最终结论。这是区别于传统 Pipeline 的核心——Agent 的行为路径不是预定义的，而是由 LLM 实时推理决定的。

#### 同源能力 2：三层工具抽象（Tools → Skills → SubAgent）

```
Claude Code 工具体系:                    本系统工具体系:
┌─────────────────────────┐              ┌─────────────────────────┐
│ Layer 3: Task SubAgent  │              │ Layer 3: SubAgent       │
│  独立上下文，并行探索     │              │  独立上下文，3轮上限     │
├─────────────────────────┤              ├─────────────────────────┤
│ Layer 2: Skills         │              │ Layer 2: Skills         │
│  预编排复合工作流         │              │  recon / error_chain /  │
│  (Explore, Plan, etc.)  │              │  timeline_correlate     │
├─────────────────────────┤              ├─────────────────────────┤
│ Layer 1: Atomic Tools   │              │ Layer 1: Atomic Tools   │
│  Read/Write/Grep/Glob/  │              │  ripgrep/read_file/     │
│  Bash/WebSearch...      │              │  list_dir/find_time...  │
└─────────────────────────┘              └─────────────────────────┘
```

这是本系统与 Claude Code 最核心的架构同源点。Claude Code 的 Explore Agent、Plan Agent 本质上就是预编排的 Skill；其 Task 工具可以派出独立子 Agent 在隔离上下文中执行任务——这与本系统的 `delegate_subtask` 设计完全一致。

#### 同源能力 3：上下文窗口管理

Claude Code 和本系统都面临同一个工程挑战：多轮工具调用会快速耗尽 LLM 上下文窗口。两者采用了相似的解决策略：

| 策略 | Claude Code | 本系统 |
|------|------------|--------|
| 工具结果截断 | 超长结果自动摘要 | 保留头 20 行 + 尾 10 行 + 中间统计 |
| 历史消息压缩 | 早期消息自动压缩 | 滑动窗口，保留 system + 最近 6 条 |
| Token 估算 | 内置 tokenizer | 中英文混合估算（中文×2 + 英文×0.4） |
| 子 Agent 隔离 | 独立上下文堆 | 独立 messages 列表，结果截断 2000 字符 |

#### 同源能力 4：知识持久化与跨会话记忆

Claude Code 通过 Memory 文件（`CLAUDE.md`、`~/.claude/memory/`）实现跨会话的知识持久化。本系统采用了同样的理念，但针对日志排查场景做了更精细的分层：

| 维度 | Claude Code Memory | 本系统知识库 |
|------|-------------------|-------------|
| 存储格式 | Markdown 文件 | JSON（结构化）+ Markdown（策略卡片） |
| 写入方式 | Agent 自动写入 | Agent 自动写入 JSON + 人类维护 MD |
| 检索方式 | 启动时全量注入 Prompt | 按需关键词检索，不注入 Prompt |
| 容量控制 | 文件行数限制（200行） | 单次检索上限 5 条/源，MD 截断 1500 字符 |

本系统的"按需检索"设计是对 Claude Code "全量注入"模式的改进——当知识库积累到数百条时，全量注入会严重挤占推理上下文，而按需检索只在需要时拉取相关知识。

### 5.4 与 OpenHands / SWE-Agent 的对比

OpenHands（原 OpenDevin）和 SWE-Agent 是开源社区最具影响力的软件工程 Agent，本系统借鉴了其核心理念并针对日志分析场景做了差异化设计：

#### 共同理念：Agent-Computer Interface（ACI）

SWE-Agent 提出的 ACI 核心思想是：为 LLM 设计专用的工具接口，而非让 LLM 直接操作原始 shell。本系统完全遵循这一理念：

```
SWE-Agent ACI:                          本系统 ACI:
  open(file, line)                        read_file_range(file, start, end)
  search_dir(term, dir)                   ripgrep_search(dir, regex)
  find_file(name, dir)                    list_directory(dir, depth)
  edit(file, start, end, content)         find_time_range(file, start, end)
  scroll_down / scroll_up                 get_file_stats(file)
```

两者都不让 LLM 直接写 `grep` 或 `cat` 命令，而是提供语义明确、返回格式可控的专用工具。

#### 差异化：本系统的领域增强

| 维度 | OpenHands / SWE-Agent | 本系统 |
|------|----------------------|--------|
| 目标领域 | 通用软件工程（写代码、修 Bug） | 日志分析（故障根因定位） |
| 工具设计 | 面向代码编辑（open/edit/write） | 面向日志搜索（ripgrep/时间过滤/语义检索） |
| 领域知识 | 无内置 | 六步排查框架 + 知识库 + 专家策略卡片 |
| 结果聚合 | 无预置 Skill | 错误链追踪、跨文件时间关联等复合 Skill |
| 向量检索 | 无 | Drain3 模板挖掘 + Embedding 语义检索 |

### 5.5 与传统 AIOps 平台的代际差异

| 维度 | 传统 AIOps（Splunk/Zabbix/ELK） | 本系统 |
|------|-------------------------------|--------|
| 推理方式 | 规则引擎 / 统计阈值 | LLM 多轮自主推理 |
| 故障覆盖 | 仅已知模式（需人工编写规则） | 已知 + 未知模式（Agent 自主探索） |
| 跨组件关联 | 需人工配置关联规则 | Agent 自主跨文件时间线对齐 |
| 知识积累 | 静态规则库，人工维护 | 动态积累 + 人工策略卡片双轨并行 |
| 可解释性 | 规则匹配日志 | 完整推理链 + 证据引用（文件名:行号） |
| 部署成本 | 重量级平台，需专业运维 | 轻量级 CLI，pip install 即用 |

### 5.6 小结

```
                        本系统的技术定位
                              │
          ┌───────────────────┼───────────────────┐
          │                   │                   │
    架构同源于              领域增强于            代际领先于
  Claude Code /           OpenHands /          传统 AIOps
  OpenHands               SWE-Agent            (Splunk/ELK)
          │                   │                   │
  · ReAct 循环            · 日志专用 ACI        · LLM 替代规则引擎
  · 三层工具体系          · 六步排查框架        · 自主探索未知故障
  · 子Agent 委派          · Drain3+向量检索     · 动态知识积累
  · 上下文压缩            · 知识库闭环          · 跨组件因果推理
  · 知识持久化            · 专家策略卡片        · 完整推理链可解释
```

## 六、技术亮点

### 亮点 1：六步结构化排查框架

Agent 不是自由发挥，而是严格遵循经过验证的六步排查方法论：

```
侦察 → 识别 → 关联 → 钻取 → 验证 → 报告
Recon → Identify → Correlate → Drill Down → Verify → Report
```

每一步都有对应的推荐工具和预期产出，确保排查过程系统化、可复现，避免 LLM 的随机性导致遗漏关键步骤。这一框架编码在系统提示词中，作为 Agent 的"操作规程"。

### 亮点 2：Drain3 日志模板挖掘 + 语义向量检索

传统日志分析依赖人工编写正则表达式，本系统引入 Drain3 算法自动从海量日志中提取去重模板：

```
原始日志（10万行）                    Drain3 模板（200条）
─────────────────                    ─────────────────
Device 3 HBM usage: 28.5GB/32GB     Device <*> HBM usage: <*>GB/<*>GB
Device 3 HBM usage: 31.2GB/32GB  →  （自动归并为同一模板）
Device 5 HBM usage: 25.1GB/32GB
```

模板经百炼 text-embedding-v4 向量化后存入 ChromaDB，支持自然语言语义检索。运维人员可以用"HBM 内存不足"这样的自然语言查询，而非精确的正则表达式。

### 亮点 3：GB 级日志的高效处理

系统不将日志全量加载到内存或 LLM 上下文中，而是采用"外部工具扫描 + 精准片段注入"策略：

- **ripgrep**：C 语言实现的正则搜索引擎，单文件扫描速度可达 GB/s 级别
- **按需精读**：Agent 先用 ripgrep 定位关键行号，再用 `read_file_range` 只读取前后 50 行上下文
- **结果压缩**：超过 1500 Token 的工具返回自动压缩，只保留头尾关键行和中间统计摘要

这使得系统可以处理生产环境中常见的 GB 级日志文件，而不会撞上 LLM 的上下文窗口限制。

### 亮点 4：人机协同的知识闭环

```
                    ┌──────────────┐
                    │  人类专家     │
                    │  维护 .md    │
                    │  策略卡片     │
                    └──────┬───────┘
                           │ 编辑器直接维护
                           ▼
┌──────────┐    query    ┌──────────────────┐    save     ┌──────────┐
│  Agent   │────────────▶│   知识库管理器     │◀───────────│  Agent   │
│  排查中   │◀────────────│  (统一检索接口)    │            │  确认根因 │
└──────────┘   命中历史   └──────────────────┘            └──────────┘
                           ▲
                           │ 程序化读写
                    ┌──────┴───────┐
                    │  Agent 自动   │
                    │  积累 .json   │
                    │  故障模式     │
                    └──────────────┘
```

Agent 自动积累的结构化数据（JSON）与人类专家维护的策略卡片（Markdown）各自独立存储，通过统一检索接口融合。这种设计让两种知识源可以独立演进，互不干扰。

### 亮点 5：生产级健壮性保障

| 机制 | 说明 |
|------|------|
| 最大轮次限制 | ReAct 循环最多 15 轮，防止无限推理 |
| 工具调用去重 | 相同签名的调用自动跳过，防止死循环 |
| 连续空结果护栏 | 3 次未命中后注入策略调整提示 |
| 工具结果压缩 | 超长返回自动截断，保护上下文窗口 |
| 滑动窗口压缩 | 历史消息超限时压缩早期轮次 |
| 子 Agent 轮次限制 | 子任务最多 3 轮，结果截断 2000 字符 |
| 流式输出 | 推理过程实时展示，用户可随时观察进度 |

---

## 七、关键能力技术细节

> 本章面向业务专家和技术评审，详细说明每项核心能力的实现原理和数据流。

### 7.1 日志模板挖掘：Drain3 算法

**问题**：生产环境日志量巨大（单文件数十万行），其中大量是同一模式的重复日志（如心跳、指标上报），直接交给 LLM 处理既浪费 Token 又淹没关键信息。

**解决方案**：使用 Drain3（业界标准的在线日志解析算法）自动将海量日志归并为去重模板。

**算法原理**：

```
Drain3 使用固定深度的前缀树（Parse Tree）对日志进行聚类：

                        [Root]
                       /      \
              [长度=10]        [长度=12]
              /      \              \
         [Device]  [HCCL]      [RuntimeError]
           /          \              \
    模板A: Device <*>   模板B: HCCL    模板C: RuntimeError:
    HBM usage: <*>     AllReduce      <*> failed: <*>
                       failed on
                       rank <*>

关键参数：
  - drain_sim_th = 0.4   相似度阈值，低于此值创建新模板
  - drain_depth = 4       前缀树深度，控制聚类粒度
```

**数据流**：

```
原始日志文件                    预处理                      Drain3 聚类
─────────────                  ──────                      ──────────
2025-07-20 03:00:12            去除时间戳前缀               匹配前缀树
[ERROR] Device 3     ──────▶   去除日志级别标签   ──────▶   计算与已有模板
HBM alloc failed               保留核心内容                 的相似度
                                                           ≥0.4 → 归入已有模板
                                                           <0.4 → 创建新模板
```

**元数据采集**：每条日志在归入模板时，同步记录以下元数据：

| 元数据字段 | 说明 | 用途 |
|-----------|------|------|
| source | 来源文件路径 | 定位故障组件 |
| count | 该模板出现次数 | 判断是否为高频异常 |
| first_seen | 首次出现时间 | 确定故障起始点 |
| last_seen | 最后出现时间 | 确定故障持续时间 |
| level_dist | 日志级别分布 | 区分 ERROR/WARN/INFO 占比 |

**防 OOM 设计**：每个文件最多采样 50000 行（`sample_lines` 参数），避免超大日志文件导致内存溢出。

### 7.2 语义向量检索：Embedding + ChromaDB

**问题**：运维人员描述故障时使用自然语言（如"内存不够了"），而日志中的表述是技术性的（如"HBM alloc failed"）。关键词匹配无法桥接这种语义鸿沟。

**解决方案**：将 Drain3 提取的日志模板向量化，存入向量数据库，支持语义相似度检索。

**离线索引流程**：

```
Drain3 模板                  百炼 Embedding API              ChromaDB
──────────                   ─────────────────              ────────
"Device <*> HBM              POST /embeddings               upsert(
 alloc failed:    ──────▶    model: text-embedding-v4  ──▶   id: "tpl_42",
 requested <*>"              dimensions: 1024                doc: "Device...",
                             encoding: float                 embedding: [0.03, ...],
                                                             metadata: {source, count, ...}
                             返回: [0.03, -0.01, ...]       )
```

**在线检索流程**：

```
Agent 调用 query_semantic_templates("内存不够")
    │
    ▼
百炼 API 将查询文本向量化 → [0.05, -0.02, ...]
    │
    ▼
ChromaDB 余弦相似度检索（cosine similarity）
    │
    ▼
返回 Top-K 最相似模板，附带元数据：
  [1] 相似度=0.847  出现次数=156
      模板: Device <*> HBM alloc failed: requested <*>, available <*>
      来源: /var/log/npu/device_log.log
      时间: 2025-07-20 02:58:30 ~ 2025-07-20 03:00:10
      级别分布: {'ERROR': 156}
```

**关键设计参数**：
- 向量维度：1024（百炼 text-embedding-v4 原生维度）
- 相似度度量：余弦相似度（cosine），适合文本语义匹配
- 批量索引：每 32 条模板一批调用 Embedding API，减少网络开销
- 持久化：ChromaDB PersistentClient，数据存储在 `.chroma_store/` 目录

### 7.3 故障模式聚合：错误链追踪（ErrorChainSkill）

**问题**：一次故障通常产生大量错误日志，但其中只有一条是根因（Root Cause），其余都是连锁反应（Symptom）。人工区分根因和症状需要丰富经验。

**解决方案**：`diagnose_error_chain` Skill 自动执行多模式搜索 → 时间排序 → 因果链构建，一次调用完成。

**执行流程**：

```
第一步：按优先级逐类搜索（5 类错误模式）
┌──────────────────────────────────────────────────────┐
│ 优先级   类别         正则表达式                        │
│ ──────  ──────       ──────────                       │
│  P0     致命错误      FATAL|panic|core.dump|segfault  │
│  P1     OOM          OOM|Out of memory|oom-kill       │
│  P2     NPU/HCCL     HCCL|EE\d{4}|aicore|device.error│
│  P3     超时          timeout|timed?.out               │
│  P4     通用错误      ERROR|FAIL|Exception|Traceback   │
└──────────────────────────────────────────────────────┘
每类最多采集 50 条命中行，防止结果爆炸。

第二步：提取时间戳，按时间全局排序
┌─────────────────────────────────────────────────┐
│ 正则提取: \d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}  │
│                                                 │
│ 排序后:                                          │
│  02:59:30 [NPU/HCCL] Device 3 HBM 97%          │
│  03:00:10 [OOM]      Device 3 HBM alloc failed  │  ← 首发错误
│  03:00:12 [NPU/HCCL] HCCL AllReduce timeout     │  ← 连锁反应
│  03:00:15 [致命错误]  Training aborted           │  ← 最终症状
└─────────────────────────────────────────────────┘

第三步：统计各类错误分布 + 构建结构化报告
```

**输出格式**（SkillResult 标准结构）：

```
【结论】发现 47 条错误，首发类型: OOM
【详情】
  错误分布:
    OOM: 3 条
    NPU/HCCL: 28 条
    致命错误: 2 条
    通用错误: 14 条
  时间线（首发 → 末发，共 47 条）:
    [OOM] device_log.log:5: Device 3 HBM alloc failed...
    [NPU/HCCL] device_log.log:6: aicore error EE9999...
    ...
【证据】
  - device_log.log:5: Device 3 HBM memory alloc failed
  - syslog.log:5: Out of memory: Kill process 28451
【建议下一步】
  - 用 read_file_range 精读首发错误的上下文
  - 用 find_time_range 查看首发错误前后 5 分钟的完整日志
```

**关键设计**：首发错误（时间最早的错误）大概率是根因，Agent 会优先对其进行钻取分析。

### 7.4 跨文件时间关联（TimelineCorrelateSkill）

**问题**：一次故障的证据分散在多个日志文件中（训练框架日志、NPU 设备日志、系统日志），人工对齐时间线费时费力。

**解决方案**：`timeline_correlate` Skill 自动从多个文件中提取指定时间窗口的日志，按时间戳全局排序合并。

**执行流程**：

```
输入: file_paths = [训练日志, NPU日志, 系统日志], 时间窗口 = 02:59:00 ~ 03:01:00

第一步：逐文件提取时间窗口内的日志（调用 find_time_range 原子工具）
  训练日志 → 5 条    NPU日志 → 8 条    系统日志 → 6 条

第二步：提取每行时间戳，按时间全局排序
  02:59:30 [NPU日志]    Device 3 HBM usage: 31.2GB/32GB (97%)
  02:59:50 [训练日志]    DataLoader worker 28 memory usage high
  03:00:02 [系统日志]    Memory pressure detected, reclaiming pages
  03:00:10 [NPU日志]    Device 3 HBM memory alloc failed        ← 因
  03:00:12 [训练日志]    HCCL AllReduce failed on rank 3         ← 果
  03:00:15 [系统日志]    Out of memory: Kill process 28451       ← 果

第三步：输出合并时间线 + 证据列表
```

**关键设计**：
- 每个文件最多提取 80 行（`max_lines=80`），合并后最多展示 60 条，防止结果过长
- 证据列表取前 10 条最关键的条目，供 Agent 后续钻取
- 来源标签 `[文件名]` 对齐到 30 字符宽度，便于视觉区分不同组件的日志

### 7.5 知识库检索机制：三源融合

**问题**：排查经验分散在不同载体中——Agent 历史积累的结构化数据、人类专家编写的策略文档。需要统一检索入口，同时控制返回量避免 Prompt 膨胀。

**检索架构**：

```
Agent 调用: query_knowledge("OOM")
                │
    ┌───────────┼───────────┐
    ▼           ▼           ▼
 patterns    insights    playbooks/
  .json       .json       *.md
    │           │           │
 关键词匹配   关键词匹配   trigger 关键词
 pattern/     insight/     匹配 YAML
 root_cause/  context      front matter
 tags 字段    字段         + 正文全文
    │           │           │
 ≤5 条        ≤5 条       ≤5 篇(截断1500字)
    │           │           │
    └───────────┼───────────┘
                ▼
         合并返回给 Agent
```

**三类数据源的存储格式**：

**① patterns.json — Agent 自动积累的故障模式**

```json
{
  "pattern": "Device HBM alloc failed + Host OOM kill，训练 step 1823 中断",
  "root_cause": "batch_size=128 导致 HBM 逼近上限，同时 num_workers=32 耗尽 host 内存",
  "fix": "batch_size 降到 64，num_workers 降到 8，启用 recompute=True",
  "tags": ["OOM", "HBM", "NPU", "MindSpore"],
  "created_at": "2026-02-26T15:40:05"
}
```

**② insights.json — Agent 自动积累的排查经验**

```json
{
  "insight": "HCCL 超时不一定是网络问题，先检查是否有某个 rank 的计算卡死导致集合通信等待",
  "context": "排查 AllReduce timeout",
  "created_at": "2025-06-20T15:00:00"
}
```

**③ playbooks/*.md — 人类专家维护的策略卡片**

```markdown
---
trigger: ["HCCL", "AllReduce", "timeout", "集合通信"]
component: HCCL/网络
priority: high
---
# HCCL 超时排查策略
## 第一步：确认超时类型
...
```

解析逻辑：正则提取 YAML front matter 中的 `trigger` 列表，检索时将用户关键词与 trigger 列表逐一比对（大小写不敏感），命中则返回正文内容（截断至 1500 字符）。

**Prompt 膨胀控制**：

| 控制手段 | 参数 | 说明 |
|---------|------|------|
| 单源条目上限 | `_MAX_RESULTS_PER_SOURCE = 5` | 每类知识源最多返回 5 条 |
| Playbook 截断 | `_MAX_PLAYBOOK_CHARS = 1500` | 单篇策略卡片超长时截断 |
| 按需检索 | Agent 主动调用 | 不在启动时注入，避免空耗上下文 |
| 合并返回 | 三源结果拼接为单个字符串 | 减少 tool message 数量 |

### 7.6 上下文窗口管理：双层压缩策略

**问题**：ReAct 多轮循环中，每轮工具返回可能包含数百行日志。经过 5-10 轮后，消息历史轻松超过 LLM 上下文窗口限制，导致推理质量下降甚至请求失败。

**第一层：工具结果即时压缩**（`compress_tool_result`）

```
原始 ripgrep 返回（350行，约 4000 Token）
    │
    ▼ 估算 Token > 1500 阈值，触发压缩
    │
保留前 20 行（通常包含首发错误）
  + 统计摘要："省略 310 行（其中 ERROR: 23, WARN: 45）"
  + 保留末 10 行（通常包含最终状态）
    │
    ▼
压缩后约 500 Token，关键信息无损
```

**第二层：滑动窗口历史压缩**（`compact_history`）

```
触发条件：总历史 Token > 24000

消息历史（15条）:
  [0] system prompt          ──▶ 永远保留原文
  [1] user 提问              ──▶ 压缩为单行摘要
  [2] assistant 第1轮推理    ──▶ 压缩为单行摘要
  [3] tool ripgrep 返回300行 ──▶ "[已压缩] Device 3 HBM... (共300行, 23处错误)"
  [4] assistant 第2轮推理    ──▶ 压缩为单行摘要
  ...
  [10-15] 最近 6 条消息      ──▶ 保留原文（当前推理需要）
```

**Token 估算算法**（中英文混合场景优化）：

```python
# 中文字符 ≈ 2 token，英文字符 ≈ 0.4 token
tokens = 中文字符数 × 2 + 非中文字符数 × 0.4
```

这是针对日志分析场景的经验公式——日志中英文关键词、数字、路径占比高，中文主要出现在 Agent 推理和报告中。

### 7.7 防循环护栏：三重保护机制

**问题**：LLM Agent 在推理过程中可能陷入死循环——反复调用同一个工具、反复搜索同一个关键词却得不到结果。

**三重保护**：

```
护栏 1：工具调用去重
─────────────────
  每次工具调用记录签名 = f"{函数名}:{参数JSON}"
  下次调用前检查签名是否已存在
  重复 → 跳过并提示 Agent 换用不同参数

护栏 2：连续空结果检测
─────────────────
  计数器 _consecutive_empty 追踪连续"未找到"次数
  连续 3 次 → 注入提示：
    "已连续 3 次未找到结果，建议：
     换用更宽泛的正则、检查目录路径、
     或用 list_directory 确认文件是否存在"
  命中结果 → 计数器归零

护栏 3：最大轮次限制
─────────────────
  ReAct 循环上限 = 15 轮（config.MAX_REACT_ROUNDS）
  子 Agent 上限 = 3 轮
  超限 → 强制终止，返回当前已有结论
```

---

## 八、功能清单

### 8.1 离线索引

```bash
python main.py index /path/to/logs
```

- 自动发现目录下所有日志文件（.log / .txt / .out / .err / .trace / .csv）
- Drain3 算法提取去重日志模板，附带元数据（来源文件、出现次数、时间范围、级别分布）
- 百炼 text-embedding-v4 批量向量化（1024 维）
- ChromaDB 持久化存储，支持增量更新

### 8.2 单次故障排查

```bash
python main.py ask /path/to/logs "训练在 step 1823 挂了，帮我查一下原因"
```

- Agent 自主执行完整的六步排查流程
- 自动侦察目录结构、搜索错误模式、跨文件关联时间线
- 输出结构化根因分析报告（故障概述、时间线、根因、影响范围、修复建议）
- 确认根因后自动保存到知识库

### 8.3 多轮对话排查

```bash
python main.py chat /path/to/logs
```

- 支持多轮追问，Agent 保持完整的推理上下文
- 可以在排查过程中追加线索、修正方向、深入某个细节
- Preserved Thinking 确保跨轮次推理连贯性

### 8.4 已支持的故障场景

| 场景 | 涉及日志层级 | 典型根因 |
|------|------------|---------|
| NPU HBM 溢出 | 设备层 + 框架层 | batch_size 过大、recompute 未开启 |
| HCCL AllReduce 超时 | 设备层 + 网络层 | 某 rank 卡死、RoCE 固件不一致、网络抖动 |
| Host OOM Kill | 系统层 + 框架层 | num_workers 过多、数据预处理内存泄漏 |
| 训练 loss 异常 | 框架层 | 梯度爆炸、学习率配置错误、数据污染 |
| NPU aicore 硬件错误 | 设备层 | 硬件故障（EE8888/EE9999 错误码） |
| 双重 OOM 叠加 | 系统层 + 设备层 | HBM 逼近上限 + Host 内存耗尽同时发生 |

---

## 九、项目结构

```
log-agent/
├── main.py                          # CLI 入口（index / ask / chat）
├── config.py                        # 全局配置（API 密钥、模型参数、路径）
│
├── agent/                           # Agent 核心
│   ├── react.py                     #   ReAct 推理循环 + 工具注册
│   ├── subagent.py                  #   子 Agent（独立上下文委派）
│   └── context.py                   #   上下文窗口管理（压缩 + 滑动窗口）
│
├── gateway/                         # LLM 网关
│   └── llm.py                       #   智谱 GLM 流式调用 + Preserved Thinking
│
├── tools/                           # 原子工具集（Layer 1）
│   ├── ripgrep.py                   #   ripgrep 正则搜索封装
│   ├── filesystem.py                #   文件系统操作（目录树 / 精读 / 元信息）
│   ├── timeline.py                  #   时间窗口过滤
│   └── semantic.py                  #   语义模板检索（百炼 Embedding + ChromaDB）
│
├── skills/                          # 复合技能集（Layer 2）
│   ├── base.py                      #   Skill 基类 + SkillResult 标准格式
│   ├── recon.py                     #   目录侦察（扫描 + 分类 + 报告）
│   ├── error_chain.py               #   错误链追踪（多模式搜索 + 因果链）
│   └── timeline_correlate.py        #   跨文件时间关联
│
├── indexer/                         # 离线索引引擎
│   ├── log_parser.py                #   Drain3 日志模板挖掘
│   └── embedder.py                  #   批量向量化 + ChromaDB 写入
│
├── knowledge/                       # 知识库系统
│   ├── manager.py                   #   统一检索 + 存储接口
│   ├── patterns.json                #   Agent 积累的故障模式
│   ├── insights.json                #   Agent 积累的排查经验
│   └── playbooks/                   #   人类专家维护的策略卡片
│       ├── npu_oom.md               #     NPU OOM 排查策略
│       └── hccl_timeout.md          #     HCCL 超时排查策略
│
├── utils/
│   └── console.py                   # Rich 终端输出（推理过程 / 工具调用 / 错误）
│
└── demo_logs/                       # 模拟演示日志
    ├── training/mindspore_train.log
    ├── npu/device_log.log
    └── system/syslog.log
```

---

## 十、快速开始

### 10.1 Agent 完整功能概览

本 Agent 具备以下核心能力，支持对**任意路径**下的日志文件进行智能分析：

| 功能 | 说明 | 命令 |
|------|------|------|
| **日志智能分析** | 对任意路径下的日志进行自主根因定位，支持 .log / .txt / .out / .err / .trace / .csv 格式 | `ask` / `chat` |
| **离线语义索引** | Drain3 模板挖掘 + 向量化，支持后续自然语言语义检索 | `index` |
| **多轮对话排查** | 保持完整推理上下文，支持追问、补充线索、深入细节 | `chat` |
| **跨文件时间关联** | 自动对齐多个日志文件的时间线，揭示跨组件因果链 | Agent 自动调用 |
| **错误链追踪** | 按优先级（FATAL→OOM→NPU→超时→通用）搜索并构建因果链 | Agent 自动调用 |
| **语义模板检索** | 用自然语言查询日志模板（如"内存不够"匹配"HBM alloc failed"） | Agent 自动调用 |
| **知识库自动积累** | 每次确认根因后自动保存故障模式和排查经验，越用越聪明 | Agent 自动调用 |
| **专家策略卡片** | 人类专家维护的 Markdown 排查策略，Agent 按需检索 | 手动维护 |
| **子 Agent 委派** | 派出独立子 Agent 在隔离上下文中验证假设，避免污染主推理链 | Agent 自动调用 |
| **GB 级日志处理** | ripgrep 引擎 + 按需精读 + 结果压缩，不受 LLM 上下文窗口限制 | Agent 自动调用 |

**日志路径说明**：Agent 接受任意文件系统路径作为日志目录，无需预先配置：

```bash
# 本地路径
python main.py ask /var/log/training/ "训练挂了"
python main.py ask /home/user/debug_logs/ "分析这些日志"
python main.py ask ./demo_logs/ "查一下故障原因"

# NAS / 挂载路径
python main.py ask /mnt/nas/job-12345/logs/ "step 1823 中断"

# 任意深度的嵌套目录（Agent 会自动递归扫描）
python main.py ask /data/cluster/node-3/npu_logs/ "NPU 报错了"
```

### 10.2 环境准备

```bash
# Python 3.11+
pip install openai chromadb rich drain3

# 安装 ripgrep（日志搜索引擎）
# Ubuntu/Debian
apt-get install ripgrep
# macOS
brew install ripgrep
```

### 10.3 配置 API 密钥

编辑 `config.py`，填入实际的 API 密钥：

```python
# 智谱 GLM（核心推理 LLM）
LLM_API_KEY = "your-zhipu-api-key"
LLM_BASE_URL = "https://api.z.ai/api/paas/v4/"
LLM_MODEL = "glm-5"

# 阿里云百炼（Embedding 向量化）
EMBEDDING_API_KEY = "your-dashscope-api-key"
EMBEDDING_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_MODEL = "text-embedding-v4"
```

### 10.4 使用示例

```bash
# 步骤1：离线索引日志模板（首次使用或日志更新后执行）
python main.py index /var/log/training/

# 步骤2：单次故障排查
python main.py ask /var/log/training/ "训练在 step 1823 中断，请分析根因"

# 步骤3：多轮对话深入排查
python main.py chat /var/log/training/
```

### 10.5 添加专家策略卡片

在 `knowledge/playbooks/` 下新建 `.md` 文件即可，格式示例：

```markdown
---
trigger: ["OOM", "Out of memory", "oom-kill", "HBM", "内存溢出"]
component: NPU/MindSpore
priority: high
---

# NPU OOM 排查策略

## 第一步：区分 Host OOM 与 Device OOM
- Host OOM：查 dmesg / syslog 中的 oom-kill 记录
- Device OOM：查 NPU 设备日志中的 HBM alloc failed

## 第二步：定位内存消耗源
- Host 侧：检查 num_workers 数量、数据预处理管道
- Device 侧：检查 batch_size、模型参数量、是否开启 recompute
```

Agent 在排查过程中调用 `query_knowledge("OOM")` 时会自动命中该卡片。

---

## 十一、技术栈

| 组件 | 技术选型 | 选型理由 |
|------|---------|---------|
| 核心推理 LLM | 智谱 GLM-5 | 支持 Preserved Thinking + Function Calling，中文理解能力强 |
| Embedding 模型 | 百炼 text-embedding-v4 | 1024 维，中文日志语义表示效果好，API 稳定 |
| 向量数据库 | ChromaDB | 轻量级嵌入式，无需额外部署，支持余弦相似度 |
| 日志模板挖掘 | Drain3 | 业界标准的在线日志解析算法，无需预训练 |
| 日志搜索引擎 | ripgrep (rg) | C 语言实现，GB/s 级扫描速度，正则支持完善 |
| 终端 UI | Rich | 流式输出、彩色高亮、进度展示 |
| LLM 调用协议 | OpenAI 兼容接口 | 智谱和百炼均兼容，统一调用方式 |

---

## 十二、演进路线

### 已完成

- [x] ReAct Agent 核心引擎（多轮推理 + 工具调用）
- [x] 三层工具体系（Tools → Skills → SubAgent）
- [x] 六步结构化排查框架
- [x] Drain3 日志模板挖掘 + 语义向量检索
- [x] 知识库系统（自动积累 + 人工策略卡片）
- [x] 上下文窗口管理（压缩 + 滑动窗口 + 防循环护栏）
- [x] Preserved Thinking 多轮推理连贯性
- [x] 智谱 GLM + 百炼 Embedding API 对接验证

### 规划中

- [ ] Wiki 知识图谱模块：从日志中自动构建组件依赖关系图
- [ ] Web UI 交互界面：可视化排查过程和时间线
- [ ] 告警联动：对接华为云 CES 告警，自动触发排查
- [ ] 多集群支持：跨节点日志采集与统一分析
- [ ] 排查报告导出：Markdown / PDF 格式的正式报告
- [ ] 更多 Skill 扩展：网络拓扑分析、性能瓶颈定位、配置漂移检测

---

## 十三、总结

本系统是面向华为云昇腾 NPU 大模型训练场景的智能日志分析 Agent，核心创新点在于：

1. **ReAct 自主推理**：不依赖预定义规则，Agent 自主探索、自主决策，适应未知故障模式
2. **三层工具抽象**：Tools → Skills → SubAgent 的层次化设计，兼顾灵活性与效率
3. **人机协同知识库**：Agent 自动积累 + 人类专家维护，形成持续进化的经验闭环
4. **生产级工程化**：上下文管理、防循环护栏、GB 级日志处理等机制确保系统在真实环境中稳定运行

系统已完成核心功能开发和 API 连通性验证，具备在实际生产环境中试点部署的条件。
