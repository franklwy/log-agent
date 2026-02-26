"""时间线工具：按时间窗口过滤日志，支持跨文件时间关联。"""

import re
import shutil
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Optional

# 常见日志时间戳正则（覆盖主流格式）
_TS_PATTERNS = [
    # 2024-01-15 10:30:45.123
    (r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", "%Y-%m-%d %H:%M:%S"),
    # 2024/01/15 10:30:45
    (r"\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}", "%Y/%m/%d %H:%M:%S"),
    # 2024-01-15T10:30:45
    (r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", "%Y-%m-%dT%H:%M:%S"),
    # Jan 15 10:30:45
    (r"[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}", "%b %d %H:%M:%S"),
]


def _extract_timestamp(line: str) -> Optional[datetime]:
    """尝试从日志行中提取时间戳。"""
    for pattern, fmt in _TS_PATTERNS:
        m = re.search(pattern, line)
        if m:
            try:
                ts = datetime.strptime(m.group(), fmt)
                # 无年份的格式补当前年
                if ts.year == 1900:
                    ts = ts.replace(year=datetime.now().year)
                return ts
            except ValueError:
                continue
    return None


def find_time_range(
    file_path: str,
    start_time: str,
    end_time: str,
    max_lines: int = 150,
) -> str:
    """
    按时间窗口过滤日志行，支持跨文件时间关联分析。

    Args:
        file_path: 日志文件路径
        start_time: 起始时间，格式 "2024-01-15 10:30:00"
        end_time: 结束时间，格式 "2024-01-15 10:35:00"
        max_lines: 最大返回行数

    Returns:
        时间窗口内的日志行（带行号）
    """
    fpath = Path(file_path).resolve()
    if not fpath.is_file():
        return f"错误: 文件不存在 - {fpath}"

    try:
        ts_start = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
        ts_end = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return "错误: 时间格式应为 'YYYY-MM-DD HH:MM:SS'"

    matched: list[str] = []
    in_window = False

    try:
        with fpath.open("r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f, 1):
                ts = _extract_timestamp(line)
                if ts is not None:
                    in_window = ts_start <= ts <= ts_end
                    if ts > ts_end:
                        break
                if in_window:
                    matched.append(f"{i:>6} | {line.rstrip()}")
                    if len(matched) >= max_lines:
                        matched.append(f"... (已达 {max_lines} 行上限)")
                        break
    except Exception as e:
        return f"错误: 读取文件失败 - {e}"

    if not matched:
        return f"在 [{start_time} ~ {end_time}] 范围内未找到日志。"
    return "\n".join(matched)
