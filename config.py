"""全局配置：API 密钥、模型参数、路径常量。"""

from pathlib import Path

# ── Aliyun Bailian Embedding ──
EMBEDDING_API_KEY = "sk-ed0efabccc094d0a8ab361c27d44f37f"
EMBEDDING_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_MODEL = "text-embedding-v4"
EMBEDDING_DIMENSIONS = 1024

# ── Zhipu GLM (Core Reasoning LLM) ──
LLM_API_KEY = "4d85b43d9e084c77b852fe674911b815.1lmguvcARtgfXRoc"
LLM_BASE_URL = "https://api.z.ai/api/paas/v4/"
LLM_MODEL = "glm-5"

# ── ChromaDB ──
CHROMA_DIR = Path(__file__).parent / ".chroma_store"
CHROMA_COLLECTION = "log_templates"

# ── Knowledge Base ──
KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"
PATTERNS_FILE = KNOWLEDGE_DIR / "patterns.json"
INSIGHTS_FILE = KNOWLEDGE_DIR / "insights.json"
PLAYBOOKS_DIR = KNOWLEDGE_DIR / "playbooks"

# ── Agent ──
MAX_REACT_ROUNDS = 15
