"""控制台输出工具：用 rich 实现彩色分层打印。"""

from rich.console import Console
from rich.theme import Theme

_theme = Theme({
    "thinking": "dim italic",
    "tool_call": "bold cyan",
    "tool_result": "green",
    "error": "bold red",
    "content": "white",
})

console = Console(theme=_theme)


def print_thinking(text: str) -> None:
    """实时打印推理过程（灰色斜体）。"""
    console.print(text, style="thinking", end="")


def print_content(text: str) -> None:
    """打印 LLM 正文输出。"""
    console.print(text, style="content", end="")


def print_tool_call(name: str, args: dict) -> None:
    """打印工具调用信息。"""
    console.print(f"\n🔧 调用工具: {name}", style="tool_call")
    for k, v in args.items():
        val = v if len(str(v)) < 120 else str(v)[:120] + "..."
        console.print(f"   {k}: {val}", style="tool_call")


def print_tool_result(result: str, max_lines: int = 30) -> None:
    """打印工具返回结果（截断过长输出）。"""
    lines = result.splitlines()
    if len(lines) > max_lines:
        text = "\n".join(lines[:max_lines]) + f"\n... (共 {len(lines)} 行，已截断)"
    else:
        text = result
    console.print(text, style="tool_result")


def print_error(text: str) -> None:
    console.print(text, style="error")
