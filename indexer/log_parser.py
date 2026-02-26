"""日志解析器：遍历目录、提取日志模板（基于 Drain3），附带丰富元数据。"""

import re
from pathlib import Path
from datetime import datetime
from typing import Generator
from collections import defaultdict

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

# 常见日志文件后缀
LOG_EXTENSIONS = {".log", ".txt", ".out", ".err", ".trace", ".csv"}


def discover_log_files(root: str | Path) -> list[Path]:
    """递归发现目录下所有日志文件，跨平台兼容。"""
    root = Path(root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"路径不存在: {root}")
    if root.is_file():
        return [root]
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in LOG_EXTENSIONS:
            files.append(p)
    return sorted(files)


def _build_miner() -> TemplateMiner:
    """构建 Drain3 模板挖掘器。"""
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = 0.4
    cfg.drain_depth = 4
    cfg.profiling_enabled = False
    return TemplateMiner(config=cfg)


def _clean_line(line: str) -> str:
    """去除时间戳、PID 等高频变量前缀，保留核心内容。"""
    # 去除常见时间戳格式
    line = re.sub(
        r"^\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}[.,]?\d*\s*", "", line
    )
    # 去除日志级别标签
    line = re.sub(r"^(DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\s*", "", line)
    return line.strip()


_TS_RE = re.compile(r"\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}")
_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\b", re.I)


def _extract_ts(line: str) -> str | None:
    """尝试从原始行提取时间戳字符串。"""
    m = _TS_RE.search(line)
    return m.group() if m else None


def _extract_level(line: str) -> str | None:
    """提取日志级别。"""
    m = _LEVEL_RE.search(line)
    return m.group().upper() if m else None


def extract_templates(
    files: list[Path],
    sample_lines: int = 50000,
) -> Generator[tuple[str, dict], None, None]:
    """
    从日志文件中提取去重模板，附带丰富元数据。

    Args:
        files: 日志文件列表
        sample_lines: 每个文件最多采样行数（防止 OOM）

    Yields:
        (template_text, metadata_dict) 元组
        metadata 包含: source, count, first_seen, last_seen, level_dist
    """
    miner = _build_miner()
    # 模板 → 统计信息
    stats: dict[str, dict] = defaultdict(lambda: {
        "sources": set(),
        "count": 0,
        "first_seen": None,
        "last_seen": None,
        "levels": defaultdict(int),
    })

    for fpath in files:
        count = 0
        try:
            with fpath.open("r", encoding="utf-8", errors="ignore") as f:
                for raw_line in f:
                    raw_line = raw_line.strip()
                    if not raw_line or len(raw_line) < 10:
                        continue
                    cleaned = _clean_line(raw_line)
                    if not cleaned:
                        continue

                    result = miner.add_log_message(cleaned)
                    tpl = result["template_mined"]
                    if not tpl:
                        continue

                    s = stats[tpl]
                    s["sources"].add(str(fpath))
                    s["count"] += 1

                    ts = _extract_ts(raw_line)
                    if ts:
                        if s["first_seen"] is None or ts < s["first_seen"]:
                            s["first_seen"] = ts
                        if s["last_seen"] is None or ts > s["last_seen"]:
                            s["last_seen"] = ts

                    level = _extract_level(raw_line)
                    if level:
                        s["levels"][level] += 1

                    count += 1
                    if count >= sample_lines:
                        break
        except Exception:
            continue

    # 收集完毕，yield 带元数据的模板
    for tpl, s in stats.items():
        meta = {
            "source": "; ".join(sorted(s["sources"])),
            "count": s["count"],
            "first_seen": s["first_seen"] or "",
            "last_seen": s["last_seen"] or "",
            "level_dist": str(dict(s["levels"])),
        }
        yield tpl, meta
