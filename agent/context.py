"""上下文窗口管理：工具结果摘要压缩 + 滑动窗口，防止多轮对话撞 token 上限。"""

import re

# 粗略估算：1 个中文字符 ≈ 2 token，1 个英文单词 ≈ 1.3 token
MAX_TOOL_RESULT_TOKENS = 1500
MAX_HISTORY_TOKENS = 24000
SUMMARY_KEEP_LINES = 20


def estimate_tokens(text: str) -> int:
    """粗略估算文本 token 数。"""
    cn_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    remaining = len(text) - cn_chars
    return int(cn_chars * 2 + remaining * 0.4)


def compress_tool_result(result: str) -> str:
    """
    压缩过长的工具返回结果：保留头尾关键行 + 统计摘要。

    策略：
    - 短结果（<MAX_TOOL_RESULT_TOKENS）直接返回
    - 长结果保留前 SUMMARY_KEEP_LINES 行 + 末尾 10 行 + 中间摘要
    """
    if estimate_tokens(result) <= MAX_TOOL_RESULT_TOKENS:
        return result

    lines = result.splitlines()
    total = len(lines)

    head = lines[:SUMMARY_KEEP_LINES]
    tail = lines[-10:]

    # 统计中间省略部分的关键信息
    skipped = lines[SUMMARY_KEEP_LINES:-10]
    error_count = sum(1 for l in skipped if re.search(r"(?i)(error|fail|exception|panic)", l))
    warn_count = sum(1 for l in skipped if re.search(r"(?i)(warn|warning)", l))

    summary = f"\n... 省略 {len(skipped)} 行（其中 ERROR/FAIL: {error_count}, WARN: {warn_count}）...\n"

    return "\n".join(head) + summary + "\n".join(tail)


def compact_history(messages: list[dict]) -> list[dict]:
    """
    滑动窗口压缩：当总 token 超限时，将早期轮次的 tool 结果替换为摘要。

    保留策略：
    - system 消息永远保留
    - 最近 6 条消息保留原文
    - 更早的 tool 消息压缩为单行摘要
    """
    total = sum(estimate_tokens(m.get("content", "") or "") for m in messages)
    if total <= MAX_HISTORY_TOKENS:
        return messages

    # 找到可压缩的边界：保留 system + 最近 6 条
    keep_tail = 6
    if len(messages) <= keep_tail + 1:
        return messages

    compacted = [messages[0]]  # system

    for msg in messages[1:-keep_tail]:
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            if estimate_tokens(content) > 200:
                lines = content.splitlines()
                short = lines[0] if lines else ""
                err_count = sum(1 for l in lines if re.search(r"(?i)(error|fail)", l))
                msg = {
                    **msg,
                    "content": f"[已压缩] {short}... (共{len(lines)}行, {err_count}处错误)",
                }
        compacted.append(msg)

    compacted.extend(messages[-keep_tail:])
    return compacted
