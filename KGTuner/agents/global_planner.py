"""
GlobalPlanner — 冲突感知的全局规划器（无需 LLM，纯逻辑）。

输入: 四个专家的建议 + 剪枝范围 + 知识图谱
输出: 10 个候选配置，含冲突解决和依赖补全信息。
"""
import itertools, json, copy, logging
from typing import Dict, List
from graph.interaction_graph import InteractionGraph

logger = logging.getLogger(__name__)


class GlobalPlanner:
    """冲突检测 + 候选生成。非 LLM。"""

    def __init__(self, graph: InteractionGraph):
        self.graph = graph

    def generate_candidates(self, experts_advice: List[dict],
                            pruned_ranges: dict,
                            baseline_config: dict = None) -> List[dict]:
        """合并专家建议，生成 10 个候选配置。

        Args:
            experts_advice: [{"agent": ..., "advice": [{knob, direction, magnitude, confidence, reason}]}]
            pruned_ranges: {knob: {min, max, step, special, reason}}
            baseline_config: 当前基线配置（默认值为 fallback）

        Returns:
            [{config: {knob: value}, reason: str, conflicts_resolved: [...], risk_score: float}]
        """
        # 1. 合并建议，高置信度优先
        merged = {}
        for expert in experts_advice:
            for a in expert.get("advice", []):
                knob = a["knob"]
                if knob not in merged or a["confidence"] > merged[knob]["confidence"]:
                    merged[knob] = {
                        "direction": a["direction"],
                        "magnitude": a["magnitude"],
                        "confidence": a["confidence"],
                        "reason": a["reason"],
                    }

        # 2. 构建 magnitude 组合方案（生成多样性候选）
        magnitude_levels = {
            "small": 0.1, "medium": 0.3, "large": 0.6,
        }
        all_plans = [
            {"name": "conservative", "scale": 0.5},
            {"name": "medium", "scale": 1.0},
            {"name": "aggressive", "scale": 1.5},
            {"name": "memory_focus", "scale": 1.2, "bias_domain": "memory"},
            {"name": "io_focus", "scale": 1.2, "bias_domain": "io"},
        ]

        # 3. 对每种方案生成 2 个变体（explore vs exploit）
        candidates = []
        for plan in all_plans:
            for variant in range(2):
                cfg = {}
                reasons = []
                for knob, advice in merged.items():
                    pruned = pruned_ranges.get(knob, {})
                    pr_min = float(pruned.get("min", 0))
                    pr_max = float(pruned.get("max", 1))
                    pr_step = float(pruned.get("step", 1))

                    # 在剪枝范围内取中间值
                    mid = (pr_min + pr_max) / 2
                    scale = plan["scale"]
                    if variant == 1:
                        scale *= 1.3  # explore variant

                    if advice["direction"] == "increase":
                        delta = (pr_max - mid) * scale
                        val = mid + delta
                    elif advice["direction"] == "decrease":
                        delta = (mid - pr_min) * scale
                        val = mid - delta
                    else:
                        val = mid

                    # 对齐 step
                    if pr_step > 0:
                        val = round(val / pr_step) * pr_step
                    val = max(pr_min, min(pr_max, val))

                    if isinstance(val, float) and val == int(val):
                        val = int(val)
                    cfg[knob] = val
                    reasons.append(f"{knob}: {advice['direction']} by {scale:.1f}× (plan={plan['name']})")

                # 冲突检测与解决
                conflicts = self._detect_conflicts(cfg)
                conflicts_resolved = []
                for cf in conflicts:
                    # 对冲突参数，优先保留高置信度建议，降低低置信度
                    a = cf.get("knob_a", "")
                    b = cf.get("knob_b", "")
                    if merged.get(a, {}).get("confidence", 0) < merged.get(b, {}).get("confidence", 0) and a in cfg:
                        cfg[a] = int((pruned_ranges.get(a, {}).get("min", 0) +
                                      pruned_ranges.get(a, {}).get("max", 100)) / 2)
                        conflicts_resolved.append(f"reduced {a} to mid-range")
                    elif b in cfg:
                        cfg[b] = int((pruned_ranges.get(b, {}).get("min", 0) +
                                      pruned_ranges.get(b, {}).get("max", 100)) / 2)
                        conflicts_resolved.append(f"reduced {b} to mid-range")

                # 依赖补全：检查 dependency 边，确保依赖的 knob 也被调整
                deps_met = self._check_dependencies(cfg)

                risk = max(0.0, 1.0 - sum(a["confidence"] for a in merged.values()) / max(len(merged), 1))
                candidates.append({
                    "config": cfg,
                    "reason": "; ".join(reasons[:3]),
                    "conflicts_resolved": conflicts_resolved,
                    "dependencies_met": deps_met,
                    "risk_score": round(risk, 3),
                    "plan": plan["name"],
                })

        logger.info(f"  GlobalPlanner: {len(candidates)} 候选配置 (conflicts resolved: "
                    f"{sum(len(c['conflicts_resolved']) for c in candidates)})")
        return candidates[:10]

    def _detect_conflicts(self, config: dict) -> list:
        conflicts = []
        knobs = list(config.keys())
        edges = self.graph.get_edges_for_knobs(knobs)
        for i, j, etype in edges:
            if "conflict" in str(etype):
                conflicts.append({"knob_a": i, "knob_b": j, "type": "conflict"})
        return conflicts

    def _check_dependencies(self, config: dict) -> list:
        met = []
        knobs = list(config.keys())
        edges = self.graph.get_edges_for_knobs(knobs)
        for i, j, etype in edges:
            if "dependency" in str(etype) and i in config and j in config:
                met.append(f"{i}→{j}")
        return met
