"""统一知识库管理：跨三类知识源的存储与检索。

知识源：
  - patterns.json   Agent 自动积累的故障模式（结构化）
  - insights.json   Agent 自动积累的排查经验（结构化）
  - playbooks/*.md  人类专家维护的策略卡片（Markdown + YAML front matter）
"""

import json
import re
from pathlib import Path
from datetime import datetime

import config

# ── 路径常量（显式，方便人类维护） ──
PATTERNS_FILE = config.PATTERNS_FILE
INSIGHTS_FILE = config.INSIGHTS_FILE
PLAYBOOKS_DIR = config.PLAYBOOKS_DIR

# 单次检索返回的最大条目数，控制 token 开销
_MAX_RESULTS_PER_SOURCE = 5
_MAX_PLAYBOOK_CHARS = 1500


# ── 基础 IO ──

def _ensure_dirs() -> None:
    config.KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    PLAYBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> list[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def _save_json(path: Path, data: list[dict]) -> None:
    _ensure_dirs()
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ── 写入接口 ──

def save_pattern(
    pattern: str,
    root_cause: str,
    fix: str,
    tags: list[str] | None = None,
) -> str:
    """Agent 保存一条已确认的故障模式。"""
    records = _load_json(PATTERNS_FILE)
    records.append({
        "pattern": pattern,
        "root_cause": root_cause,
        "fix": fix,
        "tags": tags or [],
        "created_at": datetime.now().isoformat(),
    })
    _save_json(PATTERNS_FILE, records)
    return "已保存到知识库 (patterns)"


def save_insight(insight: str, context: str = "") -> str:
    """Agent 保存一条排查经验。"""
    records = _load_json(INSIGHTS_FILE)
    records.append({
        "insight": insight,
        "context": context,
        "created_at": datetime.now().isoformat(),
    })
    _save_json(INSIGHTS_FILE, records)
    return "已保存到知识库 (insights)"


# ── Playbook .md 解析 ──

_FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_playbook(path: Path) -> dict | None:
    """解析 .md 文件，提取 YAML front matter 和正文。"""
    text = path.read_text(encoding="utf-8")
    meta = {"file": path.name, "trigger": [], "component": "", "priority": ""}

    m = _FRONT_MATTER_RE.match(text)
    if m:
        for line in m.group(1).splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip(), val.strip()
            if key == "trigger":
                # 支持 YAML 列表简写: ["a", "b"] 或逗号分隔
                val = val.strip("[]")
                meta["trigger"] = [t.strip().strip('"\'') for t in val.split(",")]
            else:
                meta[key] = val
        body = text[m.end():]
    else:
        body = text

    meta["body"] = body.strip()
    return meta


# ── 各数据源检索 ──

def _search_patterns(keyword: str) -> list[str]:
    """从 patterns.json 中关键词匹配。"""
    records = _load_json(PATTERNS_FILE)
    kw = keyword.lower()
    results = []
    for r in records:
        text = f"{r['pattern']} {r['root_cause']} {' '.join(r.get('tags', []))}"
        if kw in text.lower():
            results.append(
                f"[历史案例] {r['pattern']}\n"
                f"  根因: {r['root_cause']}\n"
                f"  修复: {r['fix']}"
            )
        if len(results) >= _MAX_RESULTS_PER_SOURCE:
            break
    return results


def _search_insights(keyword: str) -> list[str]:
    """从 insights.json 中关键词匹配。"""
    records = _load_json(INSIGHTS_FILE)
    kw = keyword.lower()
    results = []
    for r in records:
        text = f"{r['insight']} {r.get('context', '')}"
        if kw in text.lower():
            results.append(f"[排查经验] {r['insight']}")
        if len(results) >= _MAX_RESULTS_PER_SOURCE:
            break
    return results


def _search_playbooks(keyword: str) -> list[str]:
    """从 playbooks/*.md 中匹配 trigger 关键词或正文。"""
    if not PLAYBOOKS_DIR.exists():
        return []
    kw = keyword.lower()
    results = []
    for md_file in sorted(PLAYBOOKS_DIR.glob("*.md")):
        meta = _parse_playbook(md_file)
        if meta is None:
            continue
        triggers = [t.lower() for t in meta.get("trigger", [])]
        hit = any(kw in t for t in triggers) or kw in meta["body"].lower()
        if hit:
            body = meta["body"]
            if len(body) > _MAX_PLAYBOOK_CHARS:
                body = body[:_MAX_PLAYBOOK_CHARS] + "\n... (截断)"
            results.append(f"[专家策略 - {meta['file']}]\n{body}")
        if len(results) >= _MAX_RESULTS_PER_SOURCE:
            break
    return results


# ── 统一检索入口 ──

def query_knowledge(keyword: str) -> str:
    """统一检索三类知识源，合并返回。供 Agent 工具调用。"""
    all_hits = []
    all_hits.extend(_search_patterns(keyword))
    all_hits.extend(_search_insights(keyword))
    all_hits.extend(_search_playbooks(keyword))

    if not all_hits:
        return f"知识库中未找到与 '{keyword}' 相关的内容。"

    header = f"知识库检索 '{keyword}'，命中 {len(all_hits)} 条："
    return header + "\n\n" + "\n\n".join(all_hits)
