"""Zhipu GLM 流式网关：实现 Preserved Thinking 的多轮对话。"""

import json
from typing import Any
from openai import OpenAI

import config
from utils.console import print_thinking, print_content


def _build_client() -> OpenAI:
    return OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
    )


def stream_chat(
    messages: list[dict],
    tools: list[dict] | None = None,
) -> dict:
    """
    流式调用 Zhipu GLM，实时打印推理过程和正文。

    Args:
        messages: 对话历史
        tools: 工具定义列表（OpenAI function calling 格式）

    Returns:
        dict with keys: reasoning, content, tool_calls
    """
    client = _build_client()

    kwargs: dict[str, Any] = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "stream": True,
        "extra_body": {
            "thinking": {"type": "enabled", "clear_thinking": False}
        },
    }
    if tools:
        kwargs["tools"] = tools

    response = client.chat.completions.create(**kwargs)

    reasoning = ""
    content = ""
    tool_calls_map: dict[int, dict] = {}

    for chunk in response:
        delta = chunk.choices[0].delta

        # ── 推理内容 ──
        rc = getattr(delta, "reasoning_content", None)
        if rc:
            reasoning += rc
            print_thinking(rc)

        # ── 正文内容 ──
        cc = getattr(delta, "content", None)
        if cc:
            content += cc
            print_content(cc)

        # ── 工具调用（分块拼接） ──
        tc = getattr(delta, "tool_calls", None)
        if tc:
            for part in tc:
                idx = part.index
                if idx not in tool_calls_map:
                    tool_calls_map[idx] = {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    }
                entry = tool_calls_map[idx]
                if part.id:
                    entry["id"] = part.id
                if part.function:
                    if part.function.name:
                        entry["function"]["name"] += part.function.name
                    if part.function.arguments:
                        entry["function"]["arguments"] += part.function.arguments

    # 按 index 排序
    sorted_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]

    return {
        "reasoning": reasoning,
        "content": content,
        "tool_calls": sorted_calls,
    }
