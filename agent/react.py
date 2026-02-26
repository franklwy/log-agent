"""ReAct Agent：自主搜索、阅读、钻取日志直到定位根因。"""

import json

import config
from gateway.llm import stream_chat
from tools.ripgrep import ripgrep_search
from tools.semantic import query_semantic_templates
from tools.filesystem import list_directory, read_file_range, get_file_stats
from tools.timeline import find_time_range
from utils.console import console, print_tool_call, print_tool_result, print_error
from agent.context import compress_tool_result, compact_history
from agent.subagent import SubAgent
from knowledge.manager import query_knowledge, save_pattern, save_insight
from skills.recon import ReconSkill
from skills.error_chain import ErrorChainSkill
from skills.timeline_correlate import TimelineCorrelateSkill

# ── OpenAI function calling 格式的工具定义 ──
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "ripgrep_search",
            "description": "在指定目录中使用 ripgrep 搜索匹配正则的日志行，适合 GB 级大文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "搜索的根目录路径",
                    },
                    "regex": {
                        "type": "string",
                        "description": "ripgrep 正则表达式",
                    },
                    "glob_pattern": {
                        "type": "string",
                        "description": "可选的文件名过滤，如 '*.log'",
                    },
                },
                "required": ["directory", "regex"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_semantic_templates",
            "description": "从本地向量库中语义检索最相似的日志模板，用于理解已知故障模式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "自然语言查询或日志片段",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回的模板数量，默认 5",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "递归展示目录树结构并标注文件大小，帮助了解日志目录布局。排查第一步应先调用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "目标目录路径",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "最大递归深度，默认 3",
                    },
                },
                "required": ["directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_range",
            "description": "按行号范围精读文件片段，用于 ripgrep 定位后查看详细上下文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "文件路径",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "起始行号（从1开始）",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "结束行号（含）",
                    },
                },
                "required": ["file_path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_file_stats",
            "description": "获取文件元信息（大小、行数、修改时间），帮助判断日志文件优先级。",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "文件路径",
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_time_range",
            "description": "按时间窗口过滤日志行，用于时间线关联分析。时间格式: 'YYYY-MM-DD HH:MM:SS'",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "日志文件路径",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "起始时间，如 '2024-01-15 10:30:00'",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "结束时间，如 '2024-01-15 10:35:00'",
                    },
                },
                "required": ["file_path", "start_time", "end_time"],
            },
        },
    },
]

# ── Skills 实例化 ──
_SKILLS = [ReconSkill(), ErrorChainSkill(), TimelineCorrelateSkill()]
_SKILL_MAP = {s.name: s for s in _SKILLS}

# 将 Skills 的 schema 追加到工具列表
for _skill in _SKILLS:
    TOOLS_SCHEMA.append(_skill.to_tool_schema())

# ── 知识库工具 schema ──
TOOLS_SCHEMA.extend([
    {
        "type": "function",
        "function": {
            "name": "query_knowledge",
            "description": "统一检索知识库：历史故障案例 + 排查经验 + 专家策略卡片，按关键词匹配。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "搜索关键词，如 'OOM'、'HCCL'、'timeout'",
                    },
                },
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_pattern",
            "description": "将本次确认的故障模式保存到知识库，供后续排查复用。仅在确认根因后调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "故障模式描述",
                    },
                    "root_cause": {
                        "type": "string",
                        "description": "根因",
                    },
                    "fix": {
                        "type": "string",
                        "description": "修复方案",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "标签列表，如 ['OOM', 'NPU']",
                    },
                },
                "required": ["pattern", "root_cause", "fix"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_insight",
            "description": "保存一条排查经验到知识库。在排查过程中发现有价值的通用经验时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "insight": {
                        "type": "string",
                        "description": "排查经验描述",
                    },
                    "context": {
                        "type": "string",
                        "description": "产生该经验的排查场景",
                    },
                },
                "required": ["insight"],
            },
        },
    },
])

# ── 工具分发（原子工具 + 知识库工具） ──
TOOL_REGISTRY = {
    "ripgrep_search": ripgrep_search,
    "query_semantic_templates": query_semantic_templates,
    "list_directory": list_directory,
    "read_file_range": read_file_range,
    "get_file_stats": get_file_stats,
    "find_time_range": find_time_range,
    "query_knowledge": query_knowledge,
    "save_pattern": save_pattern,
    "save_insight": save_insight,
}

# ── 子 Agent 委派工具 schema ──
TOOLS_SCHEMA.append({
    "type": "function",
    "function": {
        "name": "delegate_subtask",
        "description": (
            "将一个探索性子任务委派给独立的子 Agent 执行。"
            "子 Agent 拥有独立上下文窗口，最多 3 轮 ReAct，只返回摘要。"
            "适合：验证假设、在另一个文件中搜索佐证、并行探索分支线索。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "子任务描述，需包含足够上下文（文件路径、关键词等）",
                },
            },
            "required": ["task"],
        },
    },
})


def _execute_tool(name: str, arguments: str) -> str:
    """解析参数并执行对应工具或 Skill，返回结果字符串。"""
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return f"错误: 工具参数 JSON 解析失败 - {arguments}"

    print_tool_call(name, args)

    # 优先匹配 Skill
    skill = _SKILL_MAP.get(name)
    if skill is not None:
        try:
            skill_result = skill.run(**args)
            text = skill_result.to_text()
            print_tool_result(text)
            return text
        except Exception as e:
            err = f"Skill 执行异常: {e}"
            print_error(err)
            return err

    # 原子工具
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return f"错误: 未知工具 '{name}'"
    try:
        result = func(**args)
        print_tool_result(result)
        return result
    except Exception as e:
        err = f"工具执行异常: {e}"
        print_error(err)
        return err


SYSTEM_PROMPT_TEMPLATE = """\
你是一个专业的 AIOps 日志分析专家，擅长华为云服务和昇腾 (Ascend) NPU 日志的故障根因定位。
你必须严格遵循以下六步结构化排查框架，不得跳步。

# 可用能力

## 原子工具（细粒度操作）
- ripgrep_search: 正则搜索日志行
- query_semantic_templates: 语义检索已知故障模板
- list_directory / read_file_range / get_file_stats: 文件系统操作
- find_time_range: 时间窗口过滤

## 复合 Skill（一次调用完成多步编排）
- recon_directory: 目录侦察，自动扫描+分类+生成报告（推荐作为第一步）
- diagnose_error_chain: 错误链追踪，多模式搜索+时间排序+因果链
- timeline_correlate: 跨文件时间关联，对齐多文件时间线

## 知识库工具（跨会话经验复用，按需检索）
- query_knowledge: 统一检索历史案例 + 排查经验 + 专家策略卡片
- save_pattern: 确认根因后保存故障模式到知识库
- save_insight: 保存有价值的排查经验到知识库

优先使用 Skill 完成复合任务，仅在需要精细控制时降级到原子工具。

# 排查框架

## 第一步：侦察（Recon）
- 推荐直接调用 recon_directory Skill 一步完成目录侦察
- 同时调用 query_knowledge 检索历史相似故障和专家策略
- 建立心智地图：哪些是系统日志、哪些是应用日志、哪些是NPU/驱动日志

## 第二步：识别（Identify）
- 推荐调用 diagnose_error_chain Skill 自动搜索多种错误模式并构建因果链
- 用 query_semantic_templates 检索已知故障模板进行比对
- 记录所有异常点的文件名和行号

## 第三步：关联（Correlate）
- 推荐调用 timeline_correlate Skill 跨文件对齐时间线
- 确定故障的精确时间窗口（首次异常 → 最终失败）
- 识别因果链：哪个错误先出现，哪个是连锁反应

## 第四步：钻取（Drill Down）
- 用 read_file_range 精读关键错误行的上下文（前后 50 行）
- 分析堆栈跟踪、错误码、资源状态
- 如果线索不足，扩大搜索范围或换用不同正则

## 第五步：验证（Verify）
- 交叉验证：在其他日志文件中搜索相同时间窗口的佐证
- 排除干扰项：区分根因和症状
- 确认因果关系的完整性

## 第六步：报告（Report）
- 输出结构化根因分析报告，包含：
  1. 故障概述（一句话）
  2. 时间线（关键事件按时间排列）
  3. 根因分析（含证据引用：文件名:行号）
  4. 影响范围
  5. 修复建议
- 确认根因后，调用 save_pattern 保存到知识库供后续复用
- 如有通用排查经验，调用 save_insight 记录"""


class ReActAgent:
    """ReAct 循环 Agent：思考 → 行动 → 观察，直到得出结论。"""

    def __init__(self, log_dir: str | None = None):
        self.log_dir = log_dir

        self.messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE},
        ]
        # 防循环：记录历史 tool call 签名
        self._call_history: list[str] = []
        self._consecutive_empty: int = 0
        # 子 Agent 委派
        self.sub_agent = SubAgent(TOOLS_SCHEMA, TOOL_REGISTRY)

    def run(self, user_query: str) -> str:
        """
        执行完整的 ReAct 循环。

        Args:
            user_query: 用户的故障描述

        Returns:
            最终分析结论文本
        """
        context = user_query
        if self.log_dir:
            context += f"\n\n[日志目录: {self.log_dir}]"
        self.messages.append({"role": "user", "content": context})

        for round_num in range(1, config.MAX_REACT_ROUNDS + 1):
            console.rule(f"[bold]ReAct 第 {round_num} 轮[/bold]")

            # 滑动窗口压缩，防止撞 token 上限
            self.messages = compact_history(self.messages)

            result = stream_chat(self.messages, tools=TOOLS_SCHEMA)
            console.print()  # 换行

            # 构建 assistant 消息（保留 reasoning_content）
            assistant_msg = self._build_assistant_msg(result)
            self.messages.append(assistant_msg)

            # 无工具调用 → Agent 已得出结论
            if not result["tool_calls"]:
                console.rule("[bold green]分析完成[/bold green]")
                return result["content"]

            # 执行所有工具调用，追加结果
            self._process_tool_calls(result["tool_calls"])

        console.print("[bold red]已达最大轮次，强制结束[/bold red]")
        return self.messages[-1].get("content", "分析未完成")

    @staticmethod
    def _build_assistant_msg(result: dict) -> dict:
        """构建 assistant 消息，保留 reasoning_content 以实现 Preserved Thinking。"""
        msg: dict = {"role": "assistant"}
        if result["content"]:
            msg["content"] = result["content"]
        if result["reasoning"]:
            msg["reasoning_content"] = result["reasoning"]
        if result["tool_calls"]:
            msg["tool_calls"] = result["tool_calls"]
        return msg

    def _process_tool_calls(self, tool_calls: list[dict]) -> None:
        """执行工具调用，压缩过长结果后追加到消息历史。含去重检测。"""
        for tc in tool_calls:
            func_info = tc["function"]
            name = func_info["name"]
            arguments = func_info["arguments"]
            tool_call_id = tc.get("id", "")

            # 防循环：检测重复调用
            sig = f"{name}:{arguments}"
            if sig in self._call_history:
                dup_msg = f"[护栏] 检测到重复调用 {name}，已跳过。请尝试不同的参数或工具。"
                print_error(dup_msg)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": dup_msg,
                })
                continue
            self._call_history.append(sig)

            # 子 Agent 委派：特殊处理
            if name == "delegate_subtask":
                try:
                    args = json.loads(arguments)
                    print_tool_call(name, args)
                    result_text = self.sub_agent.run(args["task"])
                    print_tool_result(result_text)
                except Exception as e:
                    result_text = f"子Agent异常: {e}"
                    print_error(result_text)
            else:
                result_text = _execute_tool(name, arguments)

            # 连续空结果检测
            if "未找到" in result_text or "未检索到" in result_text:
                self._consecutive_empty += 1
            else:
                self._consecutive_empty = 0

            compressed = compress_tool_result(result_text)

            # 连续 3 次空结果时注入提示
            if self._consecutive_empty >= 3:
                compressed += "\n\n[护栏提示] 已连续 3 次未找到结果，建议：换用更宽泛的正则、检查目录路径、或用 list_directory 确认文件是否存在。"
                self._consecutive_empty = 0

            self.messages.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": compressed,
            })
