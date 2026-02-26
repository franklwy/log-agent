"""子 Agent：在独立上下文中执行探索性任务，只返回摘要给主 Agent。"""

import config
from gateway.llm import stream_chat
from utils.console import console


# 子 Agent 专用的精简 system prompt
_SUB_SYSTEM = """\
你是一个日志分析助手。你的任务是执行一个具体的探索性子任务，然后用简洁的结构化摘要返回结果。
不要做多余的分析，只返回事实性发现。输出格式：
- 发现摘要（1-2句话）
- 关键证据（列表）
- 建议的后续方向（列表）"""


class SubAgent:
    """
    轻量级子 Agent，运行在独立上下文窗口中。

    核心设计：
    - 独立的 messages 列表，不污染主 Agent 上下文
    - 最多 3 轮 ReAct，防止子任务发散
    - 只返回文本摘要给主 Agent
    """

    MAX_ROUNDS = 3

    def __init__(self, tools_schema: list[dict], tool_registry: dict):
        self.tools_schema = tools_schema
        self.tool_registry = tool_registry

    def run(self, task: str) -> str:
        """
        在独立上下文中执行子任务。

        Args:
            task: 子任务描述

        Returns:
            摘要文本（注入主 Agent 的 messages）
        """
        messages = [
            {"role": "system", "content": _SUB_SYSTEM},
            {"role": "user", "content": task},
        ]

        console.print(f"\n[dim]▸ 子Agent启动: {task[:80]}...[/dim]")

        for r in range(1, self.MAX_ROUNDS + 1):
            result = stream_chat(messages, tools=self.tools_schema)

            # 构建 assistant 消息
            msg: dict = {"role": "assistant"}
            if result["content"]:
                msg["content"] = result["content"]
            if result["reasoning"]:
                msg["reasoning_content"] = result["reasoning"]
            if result["tool_calls"]:
                msg["tool_calls"] = result["tool_calls"]
            messages.append(msg)

            if not result["tool_calls"]:
                console.print(f"[dim]▸ 子Agent完成 ({r}轮)[/dim]")
                return result["content"] or "子Agent未返回结果"

            # 执行工具调用
            self._exec_tools(messages, result["tool_calls"])

        console.print("[dim]▸ 子Agent达到轮次上限[/dim]")
        return messages[-1].get("content", "子Agent未完成")

    def _exec_tools(self, messages: list[dict], tool_calls: list[dict]) -> None:
        """执行工具调用并追加结果到子 Agent 的独立消息列表。"""
        import json
        for tc in tool_calls:
            name = tc["function"]["name"]
            args_str = tc["function"]["arguments"]
            tool_call_id = tc.get("id", "")

            func = self.tool_registry.get(name)
            if func is None:
                result = f"未知工具: {name}"
            else:
                try:
                    args = json.loads(args_str)
                    result = func(**args)
                    # 子 Agent 结果截断更激进，节省 token
                    if len(result) > 2000:
                        result = result[:2000] + "\n... (子Agent截断)"
                except Exception as e:
                    result = f"工具异常: {e}"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result,
            })
