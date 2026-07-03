"""
Auto Graph Builder：从知识库自动构建参数交互图。

数据源:
  1. GPT 知识文件 (knowledge_sources/gpt/*.txt) — 每个 knob 的 LLM 建议文本
  2. 结构化知识 (structured_knowledge/normal/*.json) — min/max/建议值
  3. 候选 knob 列表 (candidate_knobs.txt)

构建逻辑:
  - 节点: 所有出现在知识库中的 knob 名
  - dependency 边: 文本中提及另一个 knob 名
  - conflict 边: 文本包含冲突关键词 + 提及另一个 knob
"""
import os, json, glob, logging, re
from graph.interaction_graph import InteractionGraph
from config import CONFLICT_KEYWORDS, DOMAIN_KNOBS

logger = logging.getLogger(__name__)

# 所有领域 knob 的合集
ALL_TRACKED_KNOBS = set()
for knobs in DOMAIN_KNOBS.values():
    ALL_TRACKED_KNOBS.update(knobs)


def build_from_knowledge(gpt_dir: str, structured_dir: str,
                         candidate_path: str = None) -> InteractionGraph:
    """从知识文件自动构建 InteractionGraph。

    Args:
        gpt_dir: knowledge_sources/gpt/ 目录
        structured_dir: structured_knowledge/normal/ 目录
        candidate_path: candidate_knobs.txt 路径（可选，用于过滤）

    Returns:
        InteractionGraph（仅 conflict/dependency 边）
    """
    graph = InteractionGraph()

    # ── 1. 从 GPT 知识 txt 构建节点和边 ──
    txt_files = glob.glob(os.path.join(gpt_dir, "*.txt"))
    logger.info(f"扫描 {len(txt_files)} 个 GPT 知识文件...")

    knob_descriptions = {}
    for fp in txt_files:
        name = os.path.basename(fp).replace(".txt", "")
        try:
            with open(fp, "r", encoding="utf-8", errors="replace") as f:
                desc = f.read()
        except Exception:
            continue
        knob_descriptions[name] = desc
        graph.add_node(name, description=desc[:500])

    # 构建边：扫描每个 knob 的描述文本，查找对其他 knob 的引用
    all_names = set(knob_descriptions.keys())
    for name, desc in knob_descriptions.items():
        desc_lower = desc.lower()
        for other in all_names:
            if other == name:
                continue
            # 检查 other knob 是否在描述中被提及
            other_lower = other.lower()
            # 用词边界匹配避免部分匹配（如 "innodb_log_buffer_size" 匹配 "innodb_log_buffer"）
            pattern = re.compile(r'\b' + re.escape(other_lower.replace("_", " ")) + r'\b|'
                                 r'\b' + re.escape(other_lower) + r'\b')
            if not pattern.search(desc_lower):
                continue

            # 判断边类型
            is_conflict = any(kw in desc_lower for kw in CONFLICT_KEYWORDS)
            etype = "conflict" if is_conflict else "dependency"
            graph.add_edge(name, other, etype)

    # ── 2. 从结构化 JSON 补充信息 ──
    json_files = glob.glob(os.path.join(structured_dir, "*.json"))
    for fp in json_files:
        name = os.path.basename(fp).replace(".json", "")
        try:
            with open(fp) as f:
                data = json.load(f)
        except Exception:
            continue
        if name not in graph.graph:
            graph.add_node(name, description=data.get("description", ""))
        # 更新节点属性
        for key in ["min_value", "max_value", "suggested_values", "cpu", "ram"]:
            if key in data:
                graph.graph.nodes[name][key] = data[key]
        # 处理 related_knobs
        for rel in data.get("related_knobs", []):
            if isinstance(rel, dict) and "name" in rel:
                target = rel["name"]
                if target in all_names or target in ALL_TRACKED_KNOBS:
                    etype = rel.get("type", "dependency")
                    if etype in ("conflict", "dependency"):
                        graph.add_edge(name, target, etype)

    # ── 3. 统计 ──
    n_conflict = sum(1 for _, _, d in graph.graph.edges(data=True)
                     if "conflict" in str(d.get("type", "")))
    n_dep = sum(1 for _, _, d in graph.graph.edges(data=True)
                if "dependency" in str(d.get("type", "")))
    logger.info(f"AutoGraph: {len(graph)} 节点, {n_conflict} conflict 边, {n_dep} dependency 边")
    return graph


def get_knob_knowledge(knob_name: str, gpt_dir: str, structured_dir: str) -> dict:
    """获取单个 knob 的完整知识（供 Agent 使用）。

    Returns:
        {"gpt_knowledge": str, "structured": dict, "has_conflict": bool, ...}
    """
    result = {"gpt_knowledge": "", "structured": {}, "has_conflict": False}

    gpt_path = os.path.join(gpt_dir, f"{knob_name}.txt")
    if os.path.exists(gpt_path):
        with open(gpt_path, "r", encoding="utf-8", errors="replace") as f:
            result["gpt_knowledge"] = f.read()

    json_path = os.path.join(structured_dir, f"{knob_name}.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            result["structured"] = json.load(f)

    result["has_conflict"] = any(
        kw in result["gpt_knowledge"].lower() for kw in CONFLICT_KEYWORDS
    )
    return result
