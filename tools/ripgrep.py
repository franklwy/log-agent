"""ripgrep 封装：跨平台调用 rg 进行大文件正则搜索。"""

import shutil
import subprocess
import platform
from pathlib import Path
from typing import Optional


def _find_rg() -> str:
    """定位 ripgrep 可执行文件，找不到则抛出异常。"""
    rg = shutil.which("rg")
    if rg is None:
        raise FileNotFoundError(
            "未找到 ripgrep (rg)，请先安装: https://github.com/BurntSushi/ripgrep"
        )
    return rg


def ripgrep_search(
    directory: str,
    regex: str,
    max_count: int = 200,
    context_lines: int = 2,
    glob_pattern: Optional[str] = None,
) -> str:
    """
    使用 ripgrep 在指定目录中搜索匹配正则的日志行。

    Args:
        directory: 搜索根目录
        regex: 正则表达式
        max_count: 最大返回行数
        context_lines: 上下文行数
        glob_pattern: 可选文件名过滤，如 "*.log"

    Returns:
        匹配结果文本，截断到 max_count 行
    """
    rg = _find_rg()
    dir_path = Path(directory).resolve()
    if not dir_path.is_dir():
        return f"错误: 目录不存在 - {dir_path}"

    cmd = [
        rg,
        "--no-heading",
        "--line-number",
        "--max-count", str(max_count),
        "-C", str(context_lines),
    ]
    if glob_pattern:
        cmd.extend(["--glob", glob_pattern])
    cmd.extend([regex, str(dir_path)])

    # 跨平台：Windows 上不使用 shell=True
    use_shell = False
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            shell=use_shell,
        )
    except subprocess.TimeoutExpired:
        return "错误: ripgrep 搜索超时（120s）"

    if result.returncode == 0:
        return result.stdout
    if result.returncode == 1:
        return "未找到匹配结果。"
    return f"ripgrep 错误 (code={result.returncode}):\n{result.stderr}"
