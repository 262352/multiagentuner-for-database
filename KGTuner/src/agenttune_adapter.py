"""
AgentTune 适配器：LLM 驱动的 Knob Selector + Range Pruner（均含原因输出）。

严格 fail-fast: 任何步骤失败 → raise RuntimeError → 调用方 sys.exit(1)。
"""
import json, logging
from typing import Dict, List
from src.llm_deepseek import call_deepseek_json

logger = logging.getLogger(__name__)


def select_knobs(workload_features: dict, all_knobs_meta: dict,
                 db_info: dict, top_k: int = 20) -> dict:
    """使用 LLM 动态选择最重要的 K 个 knob。

    Args:
        workload_features: {"qps": ..., "read_ratio": ..., ...}
        all_knobs_meta: knobs_meta.json 内容 {"knobs": [...]}
        db_info: {"dbms": "mysql", "cpu_cores": 48, "mem_gb": 128, ...}
        top_k: 选择数量

    Returns:
        {"selected": [knob_name, ...], "reasons": {knob_name: reason_str}}

    Raises:
        RuntimeError: LLM 调用失败或 JSON 解析失败
    """
    # 格式化候选 knob
    knob_lines = []
    for k in all_knobs_meta.get("knobs", []):
        name = k["name"]
        ktype = k.get("type", "continuous")
        default = k.get("default", k.get("min", 0))
        mn = k.get("min", 0)
        mx = k.get("max", 1)
        desc = k.get("description", "")
        knob_lines.append(f"  - {name}, type={ktype}, default={default}, range=[{mn}, {mx}], desc={desc}")
    knobs_text = "\n".join(knob_lines[:200])  # 最多 200 个

    prompt = f"""你是一个数据库调优专家。请根据以下工作负载特征和数据库信息，从候选 knob 列表中选择最重要的 {top_k} 个 knob。

工作负载特征:
{json.dumps(workload_features, indent=2, ensure_ascii=False)}

数据库信息:
{json.dumps(db_info, indent=2, ensure_ascii=False)}

候选 knobs（名称, 类型, 默认值, 范围, 描述）:
{knobs_text}

请输出一个 JSON 对象，包含两个字段:
- "selected": 一个数组，按重要性降序排列 knob 名称（最多{top_k}个）
- "reasons": 一个对象，键为 knob 名称，值为选中该 knob 的原因（中文，30字以内）

只输出 JSON，不要其他内容。"""

    result = call_deepseek_json(prompt, temperature=0.5)
    if not isinstance(result, dict) or "selected" not in result or "reasons" not in result:
        raise RuntimeError(f"Knob selection 输出格式错误: {json.dumps(result, ensure_ascii=False)[:200]}")
    selected = result["selected"][:top_k]
    reasons = result.get("reasons", {})
    logger.info(f"  KnobSelector: 选中 {len(selected)} 个 knob")
    return {"selected": selected, "reasons": reasons}


def prune_ranges(selected_knobs: List[str], all_knobs_meta: dict,
                 workload_features: dict, hardware: dict) -> dict:
    """使用 LLM 对选中 knob 进行范围剪枝。

    Args:
        selected_knobs: select_knobs 输出的 knob 名列表
        all_knobs_meta: knobs_meta.json 内容
        workload_features: 工作负载特征
        hardware: {"cpu": int, "mem_gb": float, "disk_type": str}

    Returns:
        {knob_name: {"min": float, "max": float, "step": float, "special": any, "reason": str}}

    Raises:
        RuntimeError: LLM 调用失败或 JSON 解析失败
    """
    # 格式化选中的 knob 元信息
    meta_lines = []
    for k in all_knobs_meta.get("knobs", []):
        if k["name"] in selected_knobs:
            meta_lines.append(
                f"  {k['name']}: type={k.get('type','continuous')}, "
                f"default={k.get('default',k.get('min',0))}, "
                f"original_range=[{k.get('min',0)}, {k.get('max',1)}], "
                f"desc={k.get('description','')[:60]}"
            )
    meta_text = "\n".join(meta_lines)

    prompt = f"""你是一个数据库调优专家。请为以下 {len(selected_knobs)} 个选中的 knobs 逐一剪枝合理范围、步长和特殊值。

你必须为**每一个**knob输出剪枝结果，一个都不能少！

工作负载:
{json.dumps(workload_features, indent=2, ensure_ascii=False)}

硬件限制:
{json.dumps(hardware, indent=2, ensure_ascii=False)}

需要剪枝的完整 knob 列表（共{len(selected_knobs)}个）:
{json.dumps(selected_knobs)}

Knobs 元信息（名称, 类型, 默认值, 原始范围, 描述）:
{meta_text}

对于每个 knob，输出一个 JSON 对象，键为 knob 名称，值为包含以下字段的对象:
- "min": 剪枝后的最小值（数值）
- "max": 剪枝后的最大值（数值）
- "step": 推荐调整步长（数值）
- "special": 特殊值（若无特殊值则填 null）
- "reason": 剪枝理由（中文，30字以内）

例如对于 innodb_buffer_pool_size:
{{"innodb_buffer_pool_size": {{"min": 8589934592, "max": 25769803776, "step": 1073741824, "special": null, "reason": "内存128GB，buffer_pool建议64-192G范围"}}}}

只输出 JSON，必须包含上面列表中的每一个 knob！"""

    result = call_deepseek_json(prompt, temperature=0.5)
    if not isinstance(result, dict):
        raise RuntimeError(f"Range pruning 输出不是 JSON 对象: {type(result)}")

    # 检查是否覆盖所有 knob
    missing = [k for k in selected_knobs if k not in result]
    if missing:
        # 重试一次：显式要求补全缺失的 knob
        logger.warning(f"  Range pruning 缺少 {len(missing)} 个 knob，重试...")
        retry_prompt = f"""之前你为 knobs 剪枝时遗漏了以下 {len(missing)} 个 knob:
{json.dumps(missing)}

请为这些遗漏的 knob 补充剪枝结果，输出 JSON:
{{"knob_name": {{"min": ..., "max": ..., "step": ..., "special": null, "reason": "..."}}, ...}}

只输出 JSON。"""
        retry_result = call_deepseek_json(retry_prompt, temperature=0.5)
        if isinstance(retry_result, dict):
            result.update(retry_result)

    # 严格验证
    validated = {}
    for k in selected_knobs:
        if k not in result:
            raise RuntimeError(f"Range pruning 缺少 knob '{k}' 的剪枝结果（重试后仍缺失）")
        entry = result[k]
        if not isinstance(entry, dict):
            raise RuntimeError(f"Range pruning '{k}' 的值不是对象")
        try:
            validated[k] = {
                "min": float(entry.get("min") or 0),
                "max": float(entry.get("max") or 1),
                "step": float(entry.get("step") or 1),
                "special": entry.get("special"),
                "reason": str(entry.get("reason") or ""),
            }
        except (ValueError, TypeError) as e:
            raise RuntimeError(f"Range pruning '{k}' 的值无效: {entry}, 错误: {e}")
    logger.info(f"  RangePruner: 剪枝 {len(validated)} 个 knob")
    return validated
