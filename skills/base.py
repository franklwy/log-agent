"""Skill 基类：定义预编排复合工作流的统一接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class SkillResult:
    """Skill 执行结果的标准格式。"""
    summary: str = ""
    details: str = ""
    evidence: list[str] = field(default_factory=list)
    next_hints: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        parts = [f"【结论】{self.summary}"]
        if self.details:
            parts.append(f"\n【详情】\n{self.details}")
        if self.evidence:
            parts.append("\n【证据】")
            for e in self.evidence:
                parts.append(f"  - {e}")
        if self.next_hints:
            parts.append("\n【建议下一步】")
            for h in self.next_hints:
                parts.append(f"  - {h}")
        return "\n".join(parts)


class BaseSkill(ABC):
    """所有 Skill 的抽象基类。"""

    name: str = "base_skill"
    description: str = ""

    @abstractmethod
    def run(self, **kwargs) -> SkillResult:
        """执行 Skill，返回结构化结果。"""
        ...

    def to_tool_schema(self) -> dict:
        """生成 OpenAI function calling 格式的 schema，供 Agent 注册。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self._parameters_schema(),
            },
        }

    @abstractmethod
    def _parameters_schema(self) -> dict:
        """子类定义参数 JSON Schema。"""
        ...
