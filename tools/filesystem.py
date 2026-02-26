"""文件系统工具：目录探索、文件精读、元信息获取。"""

import os
from pathlib import Path
from datetime import datetime


def list_directory(
    directory: str,
    max_depth: int = 3,
    show_size: bool = True,
) -> str:
    """
    递归展示目录树结构，标注文件大小，帮助 Agent 了解日志布局。

    Args:
        directory: 目标目录
        max_depth: 最大递归深度
        show_size: 是否显示文件大小

    Returns:
        树形结构文本
    """
    root = Path(directory).resolve()
    if not root.exists():
        return f"错误: 路径不存在 - {root}"
    if root.is_file():
        return f"{root.name}  ({_human_size(root.stat().st_size)})"

    lines: list[str] = [f"{root}/"]
    _walk_tree(root, lines, prefix="", depth=0, max_depth=max_depth, show_size=show_size)

    if len(lines) > 200:
        lines = lines[:200]
        lines.append(f"... (目录内容过多，已截断至 200 行)")
    return "\n".join(lines)


def _human_size(nbytes: int) -> str:
    """字节数转人类可读格式。"""
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024
    return f"{nbytes:.1f}TB"


def _walk_tree(
    directory: Path,
    lines: list[str],
    prefix: str,
    depth: int,
    max_depth: int,
    show_size: bool,
) -> None:
    """递归构建目录树。"""
    if depth >= max_depth:
        return
    try:
        entries = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name))
    except PermissionError:
        lines.append(f"{prefix}[权限不足]")
        return

    for i, entry in enumerate(entries):
        is_last = (i == len(entries) - 1)
        connector = "└── " if is_last else "├── "
        if entry.is_dir():
            lines.append(f"{prefix}{connector}{entry.name}/")
            ext = "    " if is_last else "│   "
            _walk_tree(entry, lines, prefix + ext, depth + 1, max_depth, show_size)
        else:
            size_str = f"  ({_human_size(entry.stat().st_size)})" if show_size else ""
            lines.append(f"{prefix}{connector}{entry.name}{size_str}")


def read_file_range(
    file_path: str,
    start_line: int = 1,
    end_line: int = 100,
) -> str:
    """
    按行号范围精读文件片段，用于 ripgrep 定位后查看上下文。

    Args:
        file_path: 文件路径
        start_line: 起始行号（从1开始）
        end_line: 结束行号（含）

    Returns:
        带行号的文件内容片段
    """
    fpath = Path(file_path).resolve()
    if not fpath.is_file():
        return f"错误: 文件不存在 - {fpath}"

    start_line = max(1, start_line)
    result_lines: list[str] = []
    try:
        with fpath.open("r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f, 1):
                if i > end_line:
                    break
                if i >= start_line:
                    result_lines.append(f"{i:>6} | {line.rstrip()}")
    except Exception as e:
        return f"错误: 读取文件失败 - {e}"

    if not result_lines:
        return f"指定范围 [{start_line}-{end_line}] 无内容。"
    return "\n".join(result_lines)


def get_file_stats(file_path: str) -> str:
    """
    获取文件元信息：大小、行数、修改时间，帮助 Agent 判断优先级。

    Args:
        file_path: 文件路径

    Returns:
        格式化的文件元信息
    """
    fpath = Path(file_path).resolve()
    if not fpath.is_file():
        return f"错误: 文件不存在 - {fpath}"

    stat = fpath.stat()
    size = _human_size(stat.st_size)
    mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

    # 快速估算行数（不全量读取大文件）
    line_count = 0
    try:
        if stat.st_size > 500 * 1024 * 1024:  # >500MB 采样估算
            sample_bytes = 1024 * 1024
            with fpath.open("rb") as f:
                sample = f.read(sample_bytes)
            newlines_in_sample = sample.count(b"\n")
            line_count = int(newlines_in_sample * (stat.st_size / sample_bytes))
            count_note = "（采样估算）"
        else:
            with fpath.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 64), b""):
                    line_count += chunk.count(b"\n")
            count_note = ""
    except Exception:
        line_count = -1
        count_note = "（读取失败）"

    lines = [
        f"文件: {fpath}",
        f"大小: {size}",
        f"行数: {line_count}{count_note}",
        f"修改时间: {mtime}",
    ]
    return "\n".join(lines)
