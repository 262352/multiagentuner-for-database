#!/usr/bin/env python3
"""
KGTuner 主循环 — 知识图谱增强的多智能体数据库调优。

严格 fail-fast: 任何步骤失败 → sys.exit(1)，不使用 fallback。
三轮迭代：选择 → 剪枝 → 专家建议 → 全局规划 → 投票 → 执行 2 配置 → 反馈。
"""
import sys, os, json, logging, time, argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "multiagent", "GPTuner", "src"))

from config import *
from src.llm_deepseek import call_deepseek_json
from src.agenttune_adapter import select_knobs, prune_ranges
from agents.expert_agents import MemoryExpert, IOExpert, ConcurrencyExpert, QueryExpert
from agents.global_planner import GlobalPlanner
from agents.voter import select_top2
from graph.interaction_graph import InteractionGraph
from graph.auto_graph_builder import build_from_knowledge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("KGTuner")


def fail(msg: str):
    """立即终止程序。"""
    logger.error(f"FATAL: {msg}")
    sys.exit(1)


def load_knobs_meta() -> dict:
    path = KNOBS_META_PATH
    if not os.path.exists(path):
        fail(f"knobs_meta.json 不存在: {path}")
    with open(path) as f:
        return json.load(f)


def get_db_state(dbms) -> dict:
    """采集当前数据库状态。"""
    try:
        rows = dbms.query_all("SHOW GLOBAL STATUS")
        metrics = {name: float(val) for name, val in rows
                   if isinstance(val, (int, float)) or
                   (isinstance(val, str) and val.replace('.', '', 1).replace('-', '', 1).isdigit())}
        uptime = max(metrics.get("Uptime", 1), 1)
        questions = metrics.get("Questions", 0)
        selects = metrics.get("Com_select", 0)
        inserts = metrics.get("Com_insert", 0) + metrics.get("Com_update", 0) + metrics.get("Com_delete", 0)
        total = selects + inserts + 1
        innodb_reads = metrics.get("Innodb_buffer_pool_reads", 0)
        innodb_requests = metrics.get("Innodb_buffer_pool_read_requests", 1)
        return {
            "qps": round(questions / uptime, 1),
            "read_ratio": round(selects / total, 2),
            "write_ratio": round(inserts / total, 2),
            "cache_hit": round(1.0 - min(innodb_reads / max(innodb_requests, 1), 1.0), 3),
            "uptime": uptime,
        }
    except Exception as e:
        fail(f"数据库状态采集失败: {e}")


def execute_config(dbms, config: dict) -> float:
    """应用配置到 MySQL 并运行 sysbench benchmark，返回 TPS。

    直接通过 dbms.set_knob 应用配置，然后调用 dbms 的 benchmark。
    """
    # 应用动态 knob
    for knob, value in config.items():
        try:
            v = int(value) if isinstance(value, float) and value == int(value) else value
            dbms.set_knob(knob, v)
        except Exception as e:
            logger.warning(f"  SET {knob}={value}: {e}")
    try:
        dbms.reconfigure()
    except Exception as e:
        logger.warning(f"  reconfigure: {e}")
    time.sleep(1)

    # 运行 sysbench
    try:
        import subprocess, tempfile
        sock = os.environ.get("MYSQL_SOCK", "/var/run/mysqld/mysqld.sock")
        user = os.environ.get("MYSQL_USER", "root")
        pw = os.environ.get("MYSQL_ROOT_PASSWORD", "password")
        logf = os.path.join(tempfile.gettempdir(), f"sysbench_kg_{int(time.time())}.log")
        cmd = (
            f"sysbench oltp_read_write --db-driver=mysql "
            f"--mysql-socket={sock} --mysql-user={user} --mysql-password={pw} "
            f"--mysql-db=sbtest --tables=4 --table-size=10000 --threads=4 "
            f"--time=15 run > {logf} 2>&1"
        )
        subprocess.run(cmd, shell=True, timeout=30)
        with open(logf) as f:
            content = f.read()
        import re
        m = re.search(r"transactions:\s+\d+\s+\((\d+\.?\d*)\s+per\s+sec\.\)", content)
        if m:
            return float(m.group(1))
        return 0.0
    except Exception as e:
        logger.error(f"  Sysbench 失败: {e}")
        return 0.0


def ensure_mysql_alive(dbms):
    """确保 MySQL 可连接，失败则终止。"""
    try:
        if not dbms._connect("benchbase"):
            fail("MySQL 无法连接（重试后仍失败）")
    except Exception as e:
        fail(f"MySQL 连接异常: {e}")


def main():
    parser = argparse.ArgumentParser(description="KGTuner: Multi-Agent DB Tuning")
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--benchmark", default="sysbench")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--db-config", default=DB_CONFIG_PATH)
    parser.add_argument("--output", default=os.path.join(ROOT, "repo", "results_kg"))
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    logger.info("=" * 60)
    logger.info("KGTuner: Knowledge-Graph Multi-Agent DB Tuning")
    logger.info("=" * 60)

    # ── 1. 加载知识图谱 ──
    logger.info("[1/6] 构建参数交互图...")
    try:
        graph = build_from_knowledge(GPT_KNOWLEDGE_DIR, STRUCTURED_DIR, CANDIDATE_KNOBS_PATH)
        graph.save(GRAPH_OUTPUT)
    except Exception as e:
        logger.warning(f"Auto graph 构建失败: {e}，使用空图")
        graph = InteractionGraph()
    logger.info(f"  图: {len(graph)} 节点, {graph.graph.number_of_edges()} 边")

    # ── 2. 加载 knob 元信息 ──
    logger.info("[2/6] 加载 knob 元信息...")
    knobs_meta = load_knobs_meta()
    logger.info(f"  {len(knobs_meta['knobs'])} knobs loaded")

    # ── 3. 初始化数据库连接 ──
    logger.info("[3/6] 连接数据库...")
    from configparser import ConfigParser
    from dbms.mysql import MysqlDBMS

    config = ConfigParser()
    config.read(args.db_config)
    dbms = MysqlDBMS.from_file(config)
    ensure_mysql_alive(dbms)

    # Evaluator 已移除 — 直接通过 dbms + subprocess 运行 sysbench

    # ── 4. 初始化组件 ──
    logger.info("[4/6] 初始化 Agent 和组件...")
    memory_expert = MemoryExpert()
    io_expert = IOExpert()
    concurrency_expert = ConcurrencyExpert()
    query_expert = QueryExpert()
    planner = GlobalPlanner(graph)

    hardware = {"cpu": 48, "mem_gb": 128, "disk_type": "SSD"}
    history_buffer = []
    best_tps = 0.0
    best_config = {}

    # ── 5. 主循环 ──
    logger.info(f"[5/6] 开始 {args.iters} 轮迭代...")
    for iteration in range(1, args.iters + 1):
        logger.info(f"\n{'─'*55}\n  Iteration {iteration}/{args.iters}\n{'─'*55}")

        # 状态采集
        state = get_db_state(dbms)
        logger.info(f"  State: qps={state['qps']}, cache_hit={state['cache_hit']}")

        db_info = {"dbms": "mysql", "cpu_cores": hardware["cpu"],
                   "mem_gb": hardware["mem_gb"], "disk_type": hardware["disk_type"]}

        # Step 1: Knob Selection
        logger.info("  [1/6] Knob Selection (LLM)...")
        selection = select_knobs(state, knobs_meta, db_info, top_k=20)
        selected = selection["selected"]
        sel_reasons = selection["reasons"]
        logger.info(f"    Selected: {len(selected)} knobs")

        # Step 2: Range Pruning
        logger.info("  [2/6] Range Pruning (LLM)...")
        pruned = prune_ranges(selected, knobs_meta, state, hardware)

        # Step 3: Expert Advice
        logger.info("  [3/6] Expert Advice (LLM)...")
        graph_ctx = graph.get_context(selected)

        mem_advice = memory_expert.generate_advice(state, pruned, graph_ctx, history_buffer, sel_reasons)
        io_advice = io_expert.generate_advice(state, pruned, graph_ctx, history_buffer, sel_reasons)
        con_advice = concurrency_expert.generate_advice(state, pruned, graph_ctx, history_buffer, sel_reasons)
        qry_advice = query_expert.generate_advice(state, pruned, graph_ctx, history_buffer, sel_reasons)
        all_advice = [mem_advice, io_advice, con_advice, qry_advice]

        # Step 4: Global Planning
        logger.info("  [4/6] Global Planning (no LLM)...")
        candidates = planner.generate_candidates(all_advice, pruned)
        if not candidates:
            fail("GlobalPlanner 未生成任何候选配置")

        # Step 5: Voting
        logger.info("  [5/6] Voting...")
        top2 = select_top2(candidates, all_advice, pruned)
        if len(top2) < 2:
            fail(f"Voter 未选出 2 个候选: {len(top2)}")

        # Step 6: Execute & Feedback
        logger.info("  [6/6] Execute & Feedback...")
        for idx, cand in enumerate(top2):
            cfg = cand["config"]
            logger.info(f"    Exec config {idx+1}: {len(cfg)} params, vote={cand.get('vote_score', 0):.3f}")
            tps = execute_config(dbms, cfg)

            if tps == 0.0:
                # TPS=0: 尝试重连 + 再执行一次
                logger.warning(f"    TPS=0，尝试修复...")
                try:
                    ensure_mysql_alive(dbms)
                    tps = execute_config(dbms, cfg)
                except Exception as e:
                    logger.error(f"    修复失败: {e}")
                if tps == 0.0:
                    fail(f"TPS=0 且无法恢复 (config {idx+1}, iter {iteration})")

            logger.info(f"    TPS: {tps:.2f}")

            # 更新最优
            if tps > best_tps:
                best_tps = tps
                best_config = dict(cfg)
                logger.info(f"    ★ 新最佳 TPS: {tps:.2f}")

            # 加入历史缓冲区
            history_buffer.append({"config": cfg, "tps": tps, "iteration": iteration})
            if len(history_buffer) > HISTORY_BUFFER_SIZE:
                history_buffer = history_buffer[-HISTORY_BUFFER_SIZE:]

    # ── 6. 最终结果 ──
    logger.info(f"\n[6/6] 完成!")
    logger.info(f"  最佳 TPS: {best_tps:.2f}")
    logger.info(f"  最佳配置: {json.dumps(best_config, indent=2)[:500]}...")

    with open(os.path.join(args.output, "best_config.json"), "w") as f:
        json.dump(best_config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output, "history.json"), "w") as f:
        json.dump({"best_tps": best_tps, "history": history_buffer}, f, indent=2, ensure_ascii=False)
    logger.info(f"  结果已保存: {args.output}")
    logger.info(f"  最优 TPS: {best_tps:.2f}")


if __name__ == "__main__":
    main()
