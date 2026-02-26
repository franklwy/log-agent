"""Skill: 跨文件时间关联 — 对齐多个日志文件的时间线，发现因果关系。"""

import re
from pathlib import Path
from skills.base import BaseSkill, SkillResult
from tools.timeline import find_time_range
from tools.filesystem import get_file_stats


class TimelineCorrelateSkill(BaseSkill):
    """一次调用完成：识别时间窗口 → 跨文件提取 → 时间线对齐。"""

    name = "timeline_correlate"
    description = (
        "给定一个时间窗口和多个日志文件，自动提取各文件在该窗口内的日志，"
        "按时间线对齐合并，用于发现跨组件的因果关系。"
    )

    _TS_RE = re.compile(r"\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}")

    def _parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "file_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "要关联的日志文件路径列表",
                },
                "start_time": {
                    "type": "string",
                    "description": "起始时间，格式 'YYYY-MM-DD HH:MM:SS'",
                },
                "end_time": {
                    "type": "string",
                    "description": "结束时间，格式 'YYYY-MM-DD HH:MM:SS'",
                },
            },
            "required": ["file_paths", "start_time", "end_time"],
        }

    def run(
        self,
        file_paths: list[str],
        start_time: str,
        end_time: str,
    ) -> SkillResult:
        """执行跨文件时间关联。"""
        all_entries: list[tuple[str, str, str]] = []  # (timestamp, source, line)

        # 第一步：逐文件提取时间窗口内的日志
        for fp in file_paths:
            fname = Path(fp).name
            raw = find_time_range(fp, start_time, end_time, max_lines=80)
            if "未找到" in raw or "错误" in raw:
                continue
            for line in raw.splitlines():
                m = self._TS_RE.search(line)
                ts = m.group() if m else ""
                all_entries.append((ts, fname, line.strip()))

        if not all_entries:
            return SkillResult(
                summary=f"在 [{start_time} ~ {end_time}] 窗口内未找到日志",
                next_hints=["检查时间格式是否正确", "尝试扩大时间窗口"],
            )

        # 第二步：按时间戳全局排序
        all_entries.sort(key=lambda x: x[0])

        # 第三步：构建合并时间线
        details_lines = [
            f"时间窗口: {start_time} ~ {end_time}",
            f"关联文件: {len(file_paths)} 个",
            f"匹配条目: {len(all_entries)} 条",
            "\n合并时间线:",
        ]
        evidence = []
        for ts, src, line in all_entries[:60]:
            tag = f"[{src}]"
            details_lines.append(f"  {tag:30s} {line[:120]}")
            if len(evidence) < 10:
                evidence.append(f"{src}: {line[:150]}")

        if len(all_entries) > 60:
            details_lines.append(f"  ... 共 {len(all_entries)} 条，已截断")

        return SkillResult(
            summary=f"跨 {len(file_paths)} 个文件关联到 {len(all_entries)} 条日志",
            details="\n".join(details_lines),
            evidence=evidence,
            next_hints=[
                "关注不同文件中时间戳接近的错误，可能存在因果关系",
                "用 read_file_range 精读关键时间点的上下文",
            ],
        )
