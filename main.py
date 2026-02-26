"""AIOps 日志分析 Agent — CLI 入口。

用法:
    python main.py index <日志目录>       离线索引日志模板
    python main.py ask <日志目录> <问题>   交互式故障排查
    python main.py chat <日志目录>         多轮对话模式
"""

import sys
from pathlib import Path

from utils.console import console, print_error


def cmd_index(log_dir: str) -> None:
    """离线索引子命令。"""
    from indexer.embedder import build_index
    build_index(log_dir)


def cmd_ask(log_dir: str, query: str) -> None:
    """单次提问子命令。"""
    from agent.react import ReActAgent
    agent = ReActAgent(log_dir=log_dir)
    agent.run(query)


def cmd_chat(log_dir: str) -> None:
    """多轮对话子命令。"""
    from agent.react import ReActAgent
    console.print("[bold]进入多轮对话模式，输入 'exit' 退出[/bold]\n")
    agent = ReActAgent(log_dir=log_dir)

    while True:
        try:
            query = console.input("[bold cyan]你> [/bold cyan]")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("exit", "quit", "q"):
            break
        if not query.strip():
            continue
        agent.run(query)
        console.print()


def _usage() -> None:
    console.print(__doc__)


def main() -> None:
    args = sys.argv[1:]
    if not args:
        _usage()
        return

    command = args[0]

    if command == "index" and len(args) >= 2:
        log_dir = str(Path(args[1]).resolve())
        cmd_index(log_dir)

    elif command == "ask" and len(args) >= 3:
        log_dir = str(Path(args[1]).resolve())
        query = " ".join(args[2:])
        cmd_ask(log_dir, query)

    elif command == "chat" and len(args) >= 2:
        log_dir = str(Path(args[1]).resolve())
        cmd_chat(log_dir)

    else:
        print_error(f"未知命令或参数不足: {' '.join(args)}")
        _usage()


if __name__ == "__main__":
    main()
