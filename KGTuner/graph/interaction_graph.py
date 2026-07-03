"""
InteractionGraph — 参数交互图（仅 conflict / dependency 边）。
"""
import json
import logging
from typing import List, Dict, Tuple
import networkx as nx

logger = logging.getLogger(__name__)


class InteractionGraph:
    """有向图：节点=参数名，边=conflict|dependency。"""

    def __init__(self):
        self.graph = nx.DiGraph()

    def add_node(self, name: str, **attrs):
        self.graph.add_node(name, **attrs)

    def add_edge(self, i: str, j: str, etype: str):
        if not self.graph.has_edge(i, j):
            self.graph.add_edge(i, j, type=etype)
        elif self.graph.edges[i, j]["type"] != etype:
            self.graph.add_edge(i, j, type="both")

    @property
    def nodes(self):
        return list(self.graph.nodes)

    def get_context(self, knobs: List[str]) -> dict:
        """提取子图上下文，供 Agent prompt 使用。"""
        ctx = {}
        for k in knobs:
            if k not in self.graph:
                continue
            conflicts = []
            deps = []
            for nb in set(self.graph.predecessors(k)) | set(self.graph.successors(k)):
                e = self.graph.edges.get((k, nb), {}) or self.graph.edges.get((nb, k), {})
                t = e.get("type", "")
                if "conflict" in str(t):
                    conflicts.append(nb)
                elif "dependency" in str(t):
                    deps.append(nb)
            ctx[k] = {
                "conflicts_with": conflicts,
                "depends_on": deps,
            }
        return ctx

    def find_cross_domain_conflicts(self) -> List[Tuple[str, str]]:
        """查找跨领域冲突边。"""
        pairs = []
        for i, j, d in self.graph.edges(data=True):
            if "conflict" in str(d.get("type", "")):
                pairs.append((i, j))
        return pairs

    def get_edges_for_knobs(self, knobs: List[str]) -> List[Tuple[str, str, str]]:
        """获取指定 knob 集合内的所有边。"""
        edges = []
        for i in knobs:
            for j in knobs:
                if i >= j:
                    continue
                if self.graph.has_edge(i, j):
                    e = self.graph.edges[i, j]
                    edges.append((i, j, e["type"]))
                elif self.graph.has_edge(j, i):
                    e = self.graph.edges[j, i]
                    edges.append((j, i, e["type"]))
        return edges

    def to_dict(self) -> dict:
        return {
            "nodes": {n: dict(self.graph.nodes[n]) for n in self.graph.nodes},
            "edges": [(i, j, dict(d)) for i, j, d in self.graph.edges(data=True)],
        }

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        for n, attrs in data["nodes"].items():
            self.graph.add_node(n, **attrs)
        for i, j, attrs in data["edges"]:
            self.graph.add_edge(i, j, **attrs)

    def __len__(self):
        return len(self.graph)
