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

## 二、系统架构

### 2.1 整体架构图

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

### 2.2 核心模块说明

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

## 三、核心设计理念

### 3.1 ReAct 推理范式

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

### 3.2 三层工具体系（Tools → Skills → SubAgent）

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

### 3.3 知识库系统：人机协同的经验闭环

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

### 3.4 Preserved Thinking：保留推理链的深度思考

本系统利用智谱 GLM-5 的 **Preserved Thinking** 能力（`clear_thinking: False`），在多轮对话中保留 LLM 的完整推理链。

**传统模式**：每轮对话后 LLM 的内部推理过程被丢弃，下一轮需要重新理解上下文。

**Preserved Thinking 模式**：`reasoning_content` 作为 `assistant` 消息的一部分回传，LLM 在后续轮次中可以"回忆"之前的推理过程，保持分析的连贯性和深度。

这对于需要 5-10 轮迭代的复杂故障排查尤为关键——Agent 不会在第 6 轮忘记第 2 轮的关键发现。

### 3.5 上下文窗口管理：对抗 Token 爆炸

多轮工具调用场景下，消息历史会快速膨胀（ripgrep 单次返回可达数百行）。系统采用双层压缩策略：

| 策略 | 触发条件 | 处理方式 |
|------|---------|---------|
| 工具结果压缩 | 单次结果 > 1500 Token | 保留头 20 行 + 尾 10 行 + 中间统计摘要 |
| 滑动窗口压缩 | 总历史 > 24000 Token | 保留 system + 最近 6 条原文，早期 tool 消息压缩为单行 |

同时内置两道防循环护栏：
- **工具调用去重**：检测到相同签名（函数名+参数）的重复调用时自动跳过
- **连续空结果检测**：连续 3 次未找到结果时注入提示，引导 Agent 调整策略

---

## 四、与业界先进模式的对比

### 4.1 对比矩阵

| 维度 | 传统 AIOps 平台 | RAG + LLM 问答 | 本系统（ReAct Agent） |
|------|----------------|----------------|---------------------|
| **推理方式** | 规则引擎 / 统计阈值 | 单轮检索+生成 | 多轮自主推理+工具调用 |
| **工具使用** | 预定义 Pipeline | 无 | 13 种工具动态编排 |
| **跨文件关联** | 需人工配置关联规则 | 受限于检索窗口 | Agent 自主跨文件时间线对齐 |
| **知识积累** | 静态规则库 | 静态向量库 | 动态积累 + 人工策略卡片 |
| **可解释性** | 规则匹配日志 | 引用片段 | 完整推理链 + 证据引用 |
| **适应新故障** | 需人工添加规则 | 需重新索引 | Agent 自主探索未知模式 |
| **上下文深度** | 无状态 | 单轮 | 多轮保持推理连贯性 |

### 4.2 与主流方案的详细对比

#### vs. 传统规则引擎（如 Splunk ITSI、Zabbix）

传统方案依赖预定义的告警规则和阈值，例如"CPU > 90% 持续 5 分钟则告警"。其局限性在于：
- 规则只能覆盖已知故障模式，无法应对未见过的故障组合
- 跨组件的因果链需要人工配置关联规则，维护成本高
- 无法理解日志文本的语义，只能做关键词匹配

本系统的 ReAct Agent 能够自主探索未知故障模式，通过多轮推理构建因果链，不依赖预定义规则。

#### vs. RAG（检索增强生成）方案

RAG 方案将日志切片后向量化，用户提问时检索相关片段交给 LLM 生成回答。其局限性在于：
- 单轮检索窗口有限，无法覆盖跨文件、跨时间段的复杂故障
- 检索质量依赖切片策略，日志的时序性和上下文容易被破坏
- LLM 只能基于检索到的片段被动回答，无法主动探索

本系统将 RAG 作为工具之一（`query_semantic_templates`），而非唯一手段。Agent 可以在 RAG 检索不足时，主动使用 ripgrep、时间过滤等工具补充信息。

#### vs. 多 Agent 框架（如 AutoGen、CrewAI）

多 Agent 框架强调多个 Agent 之间的协作对话。其局限性在于：
- Agent 间通信开销大，多轮对话容易发散
- 角色分工需要预定义，灵活性不足
- 上下文在 Agent 间传递时容易丢失关键信息

本系统采用"主 Agent + 轻量子 Agent"的精简架构，主 Agent 掌控全局推理链，仅在需要并行探索时委派子 Agent，避免了多 Agent 协作的复杂性和不确定性。

---

## 五、技术亮点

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

## 六、功能清单

### 6.1 离线索引

```bash
python main.py index /path/to/logs
```

- 自动发现目录下所有日志文件（.log / .txt / .out / .err / .trace / .csv）
- Drain3 算法提取去重日志模板，附带元数据（来源文件、出现次数、时间范围、级别分布）
- 百炼 text-embedding-v4 批量向量化（1024 维）
- ChromaDB 持久化存储，支持增量更新

### 6.2 单次故障排查

```bash
python main.py ask /path/to/logs "训练在 step 1823 挂了，帮我查一下原因"
```

- Agent 自主执行完整的六步排查流程
- 自动侦察目录结构、搜索错误模式、跨文件关联时间线
- 输出结构化根因分析报告（故障概述、时间线、根因、影响范围、修复建议）
- 确认根因后自动保存到知识库

### 6.3 多轮对话排查

```bash
python main.py chat /path/to/logs
```

- 支持多轮追问，Agent 保持完整的推理上下文
- 可以在排查过程中追加线索、修正方向、深入某个细节
- Preserved Thinking 确保跨轮次推理连贯性

### 6.4 已支持的故障场景

| 场景 | 涉及日志层级 | 典型根因 |
|------|------------|---------|
| NPU HBM 溢出 | 设备层 + 框架层 | batch_size 过大、recompute 未开启 |
| HCCL AllReduce 超时 | 设备层 + 网络层 | 某 rank 卡死、RoCE 固件不一致、网络抖动 |
| Host OOM Kill | 系统层 + 框架层 | num_workers 过多、数据预处理内存泄漏 |
| 训练 loss 异常 | 框架层 | 梯度爆炸、学习率配置错误、数据污染 |
| NPU aicore 硬件错误 | 设备层 | 硬件故障（EE8888/EE9999 错误码） |
| 双重 OOM 叠加 | 系统层 + 设备层 | HBM 逼近上限 + Host 内存耗尽同时发生 |

---

## 七、项目结构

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

## 八、快速开始

### 8.1 环境准备

```bash
# Python 3.11+
pip install openai chromadb rich drain3

# 安装 ripgrep（日志搜索引擎）
# Ubuntu/Debian
apt-get install ripgrep
# macOS
brew install ripgrep
```

### 8.2 配置 API 密钥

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

### 8.3 使用示例

```bash
# 步骤1：离线索引日志模板（首次使用或日志更新后执行）
python main.py index /var/log/training/

# 步骤2：单次故障排查
python main.py ask /var/log/training/ "训练在 step 1823 中断，请分析根因"

# 步骤3：多轮对话深入排查
python main.py chat /var/log/training/
```

### 8.4 添加专家策略卡片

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

## 九、技术栈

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

## 十、演进路线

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

## 十一、总结

本系统是面向华为云昇腾 NPU 大模型训练场景的智能日志分析 Agent，核心创新点在于：

1. **ReAct 自主推理**：不依赖预定义规则，Agent 自主探索、自主决策，适应未知故障模式
2. **三层工具抽象**：Tools → Skills → SubAgent 的层次化设计，兼顾灵活性与效率
3. **人机协同知识库**：Agent 自动积累 + 人类专家维护，形成持续进化的经验闭环
4. **生产级工程化**：上下文管理、防循环护栏、GB 级日志处理等机制确保系统在真实环境中稳定运行

系统已完成核心功能开发和 API 连通性验证，具备在实际生产环境中试点部署的条件。
