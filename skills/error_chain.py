"""Skill: 错误链追踪 — 自动搜索错误模式，构建因果链。"""

import re
from skills.base import BaseSkill, SkillResult
from tools.ripgrep import ripgrep_search
from tools.filesystem import read_file_range


class ErrorChainSkill(BaseSkill):
    """一次调用完成：多模式搜索 → 按时间排序 → 构建错误因果链。"""

    name = "diagnose_error_chain"
    description = (
        "自动在日志目录中搜索多种错误模式（ERROR/FATAL/OOM/HCCL/panic等），"
        "按时间排序构建错误因果链，识别首发错误和连锁反应。"
    )

    _ERROR_PATTERNS = [
        ("致命错误", r"FATAL|panic|core.dump|segfault"),
        ("OOM", r"OOM|Out of memory|Cannot allocate|oom-kill"),
        ("NPU/HCCL", r"HCCL|EE\d{4}|davinci|device.error|aicore"),
        ("超时", r"timeout|timed?.out|deadline.exceeded"),
        ("通用错误", r"ERROR|FAIL|Exception|Traceback"),
    ]

    _TS_RE = re.compile(r"\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}")

    @classmethod
    def _extract_ts(cls, line: str) -> str:
        """从日志行提取时间戳字符串，用于排序。"""
        m = cls._TS_RE.search(line)
        return m.group() if m else ""

    def _parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "日志目录路径",
                },
                "glob_pattern": {
                    "type": "string",
                    "description": "可选文件过滤，如 '*.log'",
                },
            },
            "required": ["directory"],
        }

    def run(self, directory: str, glob_pattern: str = None) -> SkillResult:
        """执行错误链追踪。"""
        hits: list[dict] = []

        # 第一步：按优先级逐类搜索
        for category, pattern in self._ERROR_PATTERNS:
            raw = ripgrep_search(
                directory=directory,
                regex=pattern,
                max_count=50,
                context_lines=0,
                glob_pattern=glob_pattern,
            )
            if "未找到" in raw or "错误" in raw:
                continue

            for line in raw.splitlines():
                if not line.strip():
                    continue
                hits.append({
                    "category": category,
                    "line": line.strip(),
                    "ts": self._extract_ts(line),
                })

        if not hits:
            return SkillResult(
                summary="未在目录中发现明显错误模式",
                next_hints=["尝试用 ripgrep_search 搜索业务特定的错误关键词"],
            )

        # 第二步：按时间排序，构建因果链
        hits_with_ts = [h for h in hits if h["ts"]]
        hits_with_ts.sort(key=lambda x: x["ts"])
        hits_no_ts = [h for h in hits if not h["ts"]]

        # 第三步：统计各类错误数量
        from collections import Counter
        cat_counts = Counter(h["category"] for h in hits)

        # 第四步：构建报告
        details_lines = ["错误分布:"]
        for cat, cnt in cat_counts.most_common():
            details_lines.append(f"  {cat}: {cnt} 条")

        if hits_with_ts:
            details_lines.append(f"\n时间线（首发 → 末发，共 {len(hits_with_ts)} 条）:")
            for h in hits_with_ts[:20]:
                details_lines.append(f"  [{h['category']}] {h['line'][:150]}")

        evidence = [h["line"][:200] for h in (hits_with_ts or hits_no_ts)[:10]]

        first_error = hits_with_ts[0] if hits_with_ts else hits[0]
        summary = f"发现 {len(hits)} 条错误，首发类型: {first_error['category']}"

        return SkillResult(
            summary=summary,
            details="\n".join(details_lines),
            evidence=evidence,
            next_hints=[
                f"用 read_file_range 精读首发错误的上下文",
                "用 find_time_range 查看首发错误前后 5 分钟的完整日志",
                "用 query_semantic_templates 比对已知故障模式",
            ],
        )
