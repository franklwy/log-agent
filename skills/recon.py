"""Skill: 目录侦察 — 自动探索日志目录结构，识别关键文件并返回摘要。"""

import re
from skills.base import BaseSkill, SkillResult
from tools.filesystem import list_directory, get_file_stats


class ReconSkill(BaseSkill):
    """一次调用完成：目录树扫描 → 关键文件识别 → 结构化摘要。"""

    name = "recon_directory"
    description = (
        "自动侦察日志目录：扫描目录树、识别最大/最新的关键日志文件、"
        "按类型分类（系统日志/应用日志/NPU日志），返回结构化侦察报告。"
        "排查的第一步应调用此 Skill。"
    )

    # 文件名关键词 → 类型分类
    _CATEGORY_RULES = {
        "系统日志": ["syslog", "messages", "kern", "dmesg", "boot", "journal"],
        "NPU/驱动日志": ["npu", "ascend", "hccl", "davinci", "driver", "devmgr", "plog"],
        "训练框架日志": ["mindspore", "torch", "tensorflow", "training", "rank"],
        "应用日志": ["app", "service", "server", "worker", "task"],
    }

    def _parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "要侦察的日志根目录",
                },
            },
            "required": ["directory"],
        }

    def _classify(self, filename: str) -> str:
        """根据文件名关键词分类。"""
        lower = filename.lower()
        for category, keywords in self._CATEGORY_RULES.items():
            if any(kw in lower for kw in keywords):
                return category
        return "其他"

    def run(self, directory: str) -> SkillResult:
        """执行目录侦察。"""
        # 第一步：扫描目录树
        tree = list_directory(directory, max_depth=3)

        # 第二步：提取所有文件路径并获取元信息
        from pathlib import Path
        root = Path(directory).resolve()
        files_info: list[dict] = []

        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() in {".log", ".txt", ".out", ".err", ".trace", ".csv"}:
                stat = p.stat()
                files_info.append({
                    "path": str(p),
                    "name": p.name,
                    "size": stat.st_size,
                    "category": self._classify(p.name),
                })

        if not files_info:
            return SkillResult(
                summary=f"目录 {directory} 下未发现日志文件",
                details=tree,
            )

        # 第三步：按大小排序，取 Top 10 关键文件
        files_info.sort(key=lambda x: x["size"], reverse=True)
        top_files = files_info[:10]

        # 第四步：按类型分组统计
        from collections import Counter
        cat_counter = Counter(f["category"] for f in files_info)

        # 第五步：构建报告
        details_lines = [f"目录树:\n{tree}\n"]
        details_lines.append(f"日志文件总数: {len(files_info)}")
        details_lines.append("\n按类型分布:")
        for cat, cnt in cat_counter.most_common():
            details_lines.append(f"  {cat}: {cnt} 个文件")

        details_lines.append("\nTop 10 关键文件（按大小）:")
        evidence = []
        for f in top_files:
            size_mb = f["size"] / (1024 * 1024)
            line = f"  [{f['category']}] {f['name']} ({size_mb:.1f}MB) → {f['path']}"
            details_lines.append(line)
            evidence.append(f"{f['path']} ({size_mb:.1f}MB, {f['category']})")

        return SkillResult(
            summary=f"发现 {len(files_info)} 个日志文件，分布在 {len(cat_counter)} 个类别中",
            details="\n".join(details_lines),
            evidence=evidence,
            next_hints=[
                "对最大的文件使用 ripgrep_search 搜索 ERROR/FATAL",
                "对 NPU/驱动日志优先排查 HCCL 和 device 相关错误",
                "用 find_time_range 对齐多个文件的时间线",
            ],
        )
