"""
四个领域专家 Agent: Memory / IO / Concurrency / Query。
每轮根据状态、剪枝范围、图上下文、历史经验生成调优建议。
严格 fail-fast: LLM 失败 → raise RuntimeError → sys.exit(1)。
"""
import json, logging
from typing import Dict, List
from config import DOMAIN_KNOBS
from src.llm_deepseek import call_deepseek_json

logger = logging.getLogger(__name__)


class BaseExpert:
    """领域专家基类。"""

    def __init__(self, name: str, domain: str):
        self.name = name
        self.domain = domain
        self.knobs = DOMAIN_KNOBS.get(domain, [])

    def generate_advice(self, state: dict, pruned_ranges: dict,
                        graph_context: dict, history_buffer: list,
                        selection_reasons: dict) -> dict:
        """生成领域调优建议。

        Returns:
            {"agent": str, "advice": [{knob, direction, magnitude, confidence, reason}],
             "overall_confidence": float}
        """
        # 过滤出本领域的 pruned_ranges
        domain_pruned = {k: v for k, v in pruned_ranges.items() if k in self.knobs}
        domain_reasons = {k: selection_reasons.get(k, "") for k in self.knobs
                          if k in selection_reasons}

        prompt = f"""你是 MySQL {self.domain} 领域调优专家。请根据以下信息，为该领域的 knobs 提供调优建议。

当前数据库状态:
{json.dumps(state, indent=2, ensure_ascii=False)}

你负责的 knobs 及剪枝范围（含剪枝理由）:
{json.dumps(domain_pruned, indent=2, ensure_ascii=False)}

这些 knobs 被选中的原因:
{json.dumps(domain_reasons, indent=2, ensure_ascii=False)}

该领域 knob 之间的关系（来自知识图谱：冲突/依赖）:
{json.dumps(graph_context, indent=2, ensure_ascii=False) if graph_context else "无"}

历史经验（最近配置与 TPS）:
{json.dumps(history_buffer[-3:], indent=2, ensure_ascii=False) if history_buffer else "无"}

请为每个领域 knob 提供一条调优建议。输出 JSON 对象:
{{
    "advice": [
        {{"knob": "<名称>", "direction": "increase/decrease/unchanged",
          "magnitude": "small/medium/large", "confidence": 0.85, "reason": "中文理由20字内"}},
        ...
    ],
    "overall_confidence": 0.8
}}

只输出 JSON，不要其他内容。"""

        result = call_deepseek_json(prompt, temperature=0.6)
        if "advice" not in result:
            raise RuntimeError(f"专家 {self.name} 输出缺少 'advice' 字段")
        advice = result["advice"]
        if not isinstance(advice, list) or len(advice) == 0:
            raise RuntimeError(f"专家 {self.name} 返回空建议列表")

        # 验证每条建议
        for a in advice:
            for field in ["knob", "direction", "magnitude", "confidence", "reason"]:
                if field not in a:
                    raise RuntimeError(f"专家 {self.name} 建议缺少 '{field}' 字段")

        logger.info(f"  [{self.name}] {len(advice)} 条建议, confidence={result.get('overall_confidence', 0.8):.2f}")
        return {"agent": self.name, "advice": advice,
                "overall_confidence": float(result.get("overall_confidence", 0.8))}


class MemoryExpert(BaseExpert):
    def __init__(self):
        super().__init__("MemoryExpert", "memory")


class IOExpert(BaseExpert):
    def __init__(self):
        super().__init__("IOExpert", "io")


class ConcurrencyExpert(BaseExpert):
    def __init__(self):
        super().__init__("ConcurrencyExpert", "concurrency")


class QueryExpert(BaseExpert):
    def __init__(self):
        super().__init__("QueryExpert", "query")
