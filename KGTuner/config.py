"""
KMG-BO 全局配置：知识引导多智能体贝叶斯优化。
"""
import os

# ── 路径 ──
ROOT = os.path.dirname(__file__)
KNOWLEDGE_DIR = os.path.join(ROOT, "knowledge_collection", "mysql")
KNOB_INFO_DIR = os.path.join(KNOWLEDGE_DIR, "knob_info")
GPT_KNOWLEDGE_DIR = os.path.join(KNOWLEDGE_DIR, "knowledge_sources", "gpt")
STRUCTURED_DIR = os.path.join(KNOWLEDGE_DIR, "structured_knowledge", "normal")
CANDIDATE_KNOBS_PATH = os.path.join(KNOWLEDGE_DIR, "candidate_knobs.txt")
REPO_DIR = os.path.join(ROOT, "repo")
HISTORY_CSV = os.path.join(REPO_DIR, "history_flat_full.csv")
GRAPH_OUTPUT = os.path.join(REPO_DIR, "interaction_graph_auto.json")
TOP30_OUTPUT = os.path.join(REPO_DIR, "top30_knobs.json")

# ── 领域分组 ──
DOMAIN_KNOBS = {
    "memory": [
        "innodb_buffer_pool_size", "innodb_log_buffer_size",
        "tmp_table_size", "sort_buffer_size",
        "join_buffer_size", "max_heap_table_size",
    ],
    "io": [
        "innodb_io_capacity", "innodb_flush_log_at_trx_commit",
        "sync_binlog", "innodb_log_file_size",
        "innodb_read_io_threads", "innodb_write_io_threads",
    ],
    "concurrency": [
        "max_connections", "innodb_thread_concurrency",
        "innodb_lock_wait_timeout", "thread_cache_size",
        "innodb_purge_threads",
    ],
    "query": [
        "optimizer_search_depth", "eq_range_index_dive_limit",
        "range_optimizer_max_mem_size",
        "table_open_cache", "table_definition_cache",
    ],
}

# ── LLM 配置 ──
LLM_API_BASE = "https://api.deepseek.com"
LLM_API_KEY = "sk-5ed223fc017344f0a5c1d0babbde60f0"
LLM_MODEL = "deepseek-chat"

# ── 数据库 ──
DB_CONFIG_PATH = os.path.join(ROOT, "..", "multiagent", "GPTuner", "configs", "mysql.ini")

# ── 贝叶斯优化 ──
BO_BETA = 2.0         # UCB 探索系数
BO_N_RESTARTS = 5     # GP 超参优化重试次数

# ── DeepSeek V4 Pro（新 LLM 封装用）──
DEEPSEEK_API_KEY = "sk-5ed223fc017344f0a5c1d0babbde60f0"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_TEMPERATURE = 0.7
LLM_TIMEOUT = 60
LLM_MAX_RETRIES = 1      # 重试一次
LLM_MAX_TOKENS = 2000

# ── 历史缓冲区 ──
HISTORY_BUFFER_SIZE = 5

# ── 系统资源 ──
KNOBS_META_PATH = os.path.join(ROOT, "..", "OpAdviserPrivate", "repo", "knobs_meta.json")
BENCHMARK_EVALUATOR_PATH = os.path.join(ROOT, "..", "src", "benchmark_evaluator.py")
RABBIT_SRC = os.path.join(ROOT, "rabbit", "Rabbit")
AGENTTUNE_SRC = os.path.join(ROOT, "agenttune", "AgentTune")

# ── 冲突检测关键词 ──
CONFLICT_KEYWORDS = [
    "conflict", "contention", "compete", "trade-off",
    "versus", "compete with", "at the expense", "at the cost",
    "mutually exclusive", "contradict", "opposing",
]
