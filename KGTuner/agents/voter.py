"""
Voter — 专家投票筛选 Top-2 候选配置。

评分: 方向匹配 + 幅度匹配 + 范围合规，加权求和。
"""
import json, logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def select_top2(candidates: List[dict], experts_advice: List[dict],
                pruned_ranges: dict = None) -> List[dict]:
    """投票选出最优 2 个候选配置。

    Args:
        candidates: GlobalPlanner 生成的候选列表
        experts_advice: 四个专家的建议输出
        pruned_ranges: 剪枝范围 {knob: {min, max, ...}}

    Returns:
        得分最高的 2 个候选（附带得分）
    """
    if len(candidates) <= 2:
        for c in candidates:
            c["vote_score"] = 0.5
        return candidates

    # 构建专家建议索引 {knob: {direction, ...}}
    advice_index = {}
    for expert in experts_advice:
        for a in expert.get("advice", []):
            advice_index[a["knob"]] = a

    scored = []
    for cand in candidates:
        cfg = cand.get("config", {})
        score = 0.0
        matched = 0

        for knob, val in cfg.items():
            advice = advice_index.get(knob)
            if not advice:
                continue

            # 方向匹配 (0~0.4 分)
            direction_score = 0.0
            if pruned_ranges and knob in pruned_ranges:
                pr = pruned_ranges[knob]
                mid = (float(pr["min"]) + float(pr["max"])) / 2
                if advice["direction"] == "increase" and val >= mid:
                    direction_score = 0.4
                elif advice["direction"] == "decrease" and val <= mid:
                    direction_score = 0.4
                elif advice["direction"] == "unchanged" and abs(val - mid) / max(mid, 1) < 0.2:
                    direction_score = 0.4
                else:
                    direction_score = 0.1

            # 范围合规 (0~0.3 分)
            range_score = 0.0
            if pruned_ranges and knob in pruned_ranges:
                pr = pruned_ranges[knob]
                if float(pr["min"]) <= val <= float(pr["max"]):
                    range_score = 0.3
                else:
                    range_score = 0.0
            else:
                range_score = 0.15

            # 置信度加权 (0~0.3 分)
            confidence = float(advice.get("confidence", 0.5))
            conf_score = confidence * 0.3

            score += direction_score + range_score + conf_score
            matched += 1

        # 归一化
        if matched > 0:
            score = score / matched
        # 冲突惩罚
        score -= cand.get("risk_score", 0) * 0.2
        scored.append({**cand, "vote_score": round(score, 4)})

    scored.sort(key=lambda x: -x["vote_score"])
    top2 = scored[:2]
    logger.info(f"  Voter: Top-2 scores={[c['vote_score'] for c in top2]}")
    return top2
