"""
CORTEX Agent #7: KnowledgeGraphBuilder — 知识图谱构建

职责:
- 从实体和关系构建知识图谱
- 实体消歧与合并
- 图谱存储（NetworkX 内存图）
- 图谱查询（实体查找、路径搜索、邻居查询）
- 图谱导出（JSON、GraphML、GEXF）
- 图谱统计与质量评估
"""

import json
import time
import hashlib
import logging
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from .agent_base import BaseAgent

logger = logging.getLogger("cortex.agent.knowledge_graph")


@dataclass
class KGNode:
    """知识图谱节点"""
    node_id: str
    label: str
    node_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    sources: List[str] = field(default_factory=list)
    mention_count: int = 1
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "id": self.node_id,
            "label": self.label,
            "type": self.node_type,
            "properties": self.properties,
            "sources": self.sources,
            "mention_count": self.mention_count,
            "confidence": self.confidence,
        }


@dataclass
class KGEdge:
    """知识图谱边"""
    source_id: str
    target_id: str
    relation_type: str
    weight: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source_id,
            "target": self.target_id,
            "relation": self.relation_type,
            "weight": self.weight,
            "evidence_count": len(self.evidence),
        }


class KnowledgeGraph:
    """知识图谱数据结构"""

    def __init__(self):
        self.nodes: Dict[str, KGNode] = {}
        self.edges: List[KGEdge] = []
        self._adjacency: Dict[str, Set[str]] = defaultdict(set)
        self._reverse_adj: Dict[str, Set[str]] = defaultdict(set)
        self._edge_index: Dict[Tuple[str, str], int] = {}

    def add_node(self, node: KGNode) -> str:
        """添加节点，返回 node_id"""
        if node.node_id in self.nodes:
            # 合并
            existing = self.nodes[node.node_id]
            existing.mention_count += node.mention_count
            existing.confidence = max(existing.confidence, node.confidence)
            existing.sources = list(set(existing.sources + node.sources))
            for k, v in node.properties.items():
                if k not in existing.properties:
                    existing.properties[k] = v
            return node.node_id

        self.nodes[node.node_id] = node
        return node.node_id

    def add_edge(self, edge: KGEdge) -> bool:
        """添加边"""
        if edge.source_id not in self.nodes or edge.target_id not in self.nodes:
            return False

        edge_key = (edge.source_id, edge.target_id)
        if edge_key in self._edge_index:
            # 合并边
            existing_idx = self._edge_index[edge_key]
            existing = self.edges[existing_idx]
            existing.weight += edge.weight
            existing.evidence.extend(edge.evidence)
            return True

        idx = len(self.edges)
        self.edges.append(edge)
        self._edge_index[edge_key] = idx
        self._adjacency[edge.source_id].add(edge.target_id)
        self._reverse_adj[edge.target_id].add(edge.source_id)
        return True

    def get_node(self, node_id: str) -> Optional[KGNode]:
        return self.nodes.get(node_id)

    def get_neighbors(self, node_id: str, direction: str = "both") -> List[KGNode]:
        """获取邻居节点"""
        neighbor_ids = set()
        if direction in ("out", "both"):
            neighbor_ids.update(self._adjacency.get(node_id, set()))
        if direction in ("in", "both"):
            neighbor_ids.update(self._reverse_adj.get(node_id, set()))
        return [self.nodes[nid] for nid in neighbor_ids if nid in self.nodes]

    def get_edges(self, source_id: Optional[str] = None,
                  target_id: Optional[str] = None,
                  relation: Optional[str] = None) -> List[KGEdge]:
        """查询边"""
        results = []
        for edge in self.edges:
            if source_id and edge.source_id != source_id:
                continue
            if target_id and edge.target_id != target_id:
                continue
            if relation and edge.relation_type != relation:
                continue
            results.append(edge)
        return results

    def find_path(self, start_id: str, end_id: str,
                  max_depth: int = 5) -> Optional[List[str]]:
        """BFS 查找最短路径"""
        if start_id not in self.nodes or end_id not in self.nodes:
            return None

        visited = {start_id}
        queue = [(start_id, [start_id])]

        while queue:
            current, path = queue.pop(0)
            if len(path) > max_depth:
                continue

            for neighbor in self._adjacency.get(current, set()):
                if neighbor == end_id:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return None

    def get_subgraph(self, node_id: str, depth: int = 2) -> "KnowledgeGraph":
        """获取子图"""
        sub = KnowledgeGraph()
        visited = set()
        queue = [(node_id, 0)]

        while queue:
            current, d = queue.pop(0)
            if current in visited or d > depth:
                continue
            visited.add(current)

            node = self.nodes.get(current)
            if node:
                sub.add_node(node)

            # 添加边和邻居
            for edge in self.edges:
                if edge.source_id == current:
                    sub.add_edge(edge)
                    if edge.target_id not in visited:
                        queue.append((edge.target_id, d + 1))
                elif edge.target_id == current:
                    sub.add_edge(edge)
                    if edge.source_id not in visited:
                        queue.append((edge.source_id, d + 1))

        return sub

    def to_dict(self) -> Dict:
        """导出为字典"""
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
            "statistics": self.get_statistics(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def get_statistics(self) -> Dict:
        """图谱统计"""
        type_counts = defaultdict(int)
        for node in self.nodes.values():
            type_counts[node.node_type] += 1

        rel_counts = defaultdict(int)
        for edge in self.edges:
            rel_counts[edge.relation_type] += 1

        # 度数统计
        degrees = []
        for node_id in self.nodes:
            out_deg = len(self._adjacency.get(node_id, set()))
            in_deg = len(self._reverse_adj.get(node_id, set()))
            degrees.append(out_deg + in_deg)

        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "node_types": dict(type_counts),
            "relation_types": dict(rel_counts),
            "avg_degree": round(sum(degrees) / max(len(degrees), 1), 2),
            "max_degree": max(degrees) if degrees else 0,
            "connected_components": self._count_components(),
        }

    def _count_components(self) -> int:
        """计算连通分量数"""
        visited = set()
        count = 0
        for node_id in self.nodes:
            if node_id not in visited:
                count += 1
                stack = [node_id]
                while stack:
                    current = stack.pop()
                    if current in visited:
                        continue
                    visited.add(current)
                    neighbors = self._adjacency.get(current, set()) | self._reverse_adj.get(current, set())
                    stack.extend(neighbors - visited)
        return count


class KnowledgeGraphBuilder(BaseAgent):
    """
    知识图谱构建 Agent

    流程:
    1. 从 EntityExtractor 接收实体
    2. 从 RelationExtractor 接收关系
    3. 实体消歧与合并
    4. 构建图谱
    5. 计算图谱质量指标
    6. 导出图谱
    """

    def __init__(self):
        super().__init__(
            name="KnowledgeGraphBuilder",
            description="知识图谱构建·存储·查询·实体消歧·关系推理"
        )
        self._graph: Optional[KnowledgeGraph] = None

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行知识图谱构建"""
        start_time = time.time()

        # 获取实体和关系
        all_entities = context_bus.get("all_entities", [])
        all_relations = context_bus.get("all_relations", [])

        if not all_entities:
            self.logger.warning("无实体数据，跳过知识图谱构建")
            return {"status": "no_entities", "nodes": 0, "edges": 0}

        # 创建图谱
        graph = KnowledgeGraph()
        kg_config = config.knowledge_graph

        # 1. 添加实体节点
        entity_id_map: Dict[str, str] = {}
        for entity_data in all_entities:
            text = entity_data.get("text", "")
            entity_type = entity_data.get("type", "UNKNOWN")

            # 生成稳定 ID
            node_id = self._generate_node_id(text, entity_type)

            # 实体消歧
            merged_id = self._resolve_entity(
                text, entity_type, entity_id_map, graph, kg_config
            )

            node = KGNode(
                node_id=merged_id,
                label=text,
                node_type=entity_type,
                properties={
                    "normalized": entity_data.get("normalized"),
                    "confidence": entity_data.get("confidence", 0),
                },
                sources=[entity_data.get("source", "")],
                mention_count=entity_data.get("mentions", 1),
                confidence=entity_data.get("confidence", 0),
            )
            graph.add_node(node)
            entity_id_map[text] = merged_id

        # 2. 添加关系边
        for rel_data in all_relations:
            subject = rel_data.get("subject", "")
            predicate = rel_data.get("predicate", "")
            obj = rel_data.get("object", "")

            source_id = entity_id_map.get(subject)
            target_id = entity_id_map.get(obj)

            if not source_id or not target_id:
                # 创建未知实体节点
                if not source_id:
                    source_id = self._generate_node_id(subject, "UNKNOWN")
                    graph.add_node(KGNode(
                        node_id=source_id, label=subject,
                        node_type="UNKNOWN"
                    ))
                    entity_id_map[subject] = source_id
                if not target_id:
                    target_id = self._generate_node_id(obj, "UNKNOWN")
                    graph.add_node(KGNode(
                        node_id=target_id, label=obj,
                        node_type="UNKNOWN"
                    ))
                    entity_id_map[obj] = target_id

            edge = KGEdge(
                source_id=source_id,
                target_id=target_id,
                relation_type=predicate,
                weight=rel_data.get("confidence", 0.5),
                evidence=[rel_data.get("evidence", "")],
            )
            graph.add_edge(edge)

        # 3. 图谱质量评估
        stats = graph.get_statistics()

        # 4. 存储到上下文
        self._graph = graph
        context_bus.set("knowledge_graph", graph.to_dict(), source=self.name)
        context_bus.set("entity_id_map", entity_id_map, source=self.name)

        duration_ms = (time.time() - start_time) * 1000

        result = {
            "nodes": stats["total_nodes"],
            "edges": stats["total_edges"],
            "node_types": stats["node_types"],
            "relation_types": stats["relation_types"],
            "avg_degree": stats["avg_degree"],
            "connected_components": stats["connected_components"],
            "build_time_ms": round(duration_ms, 1),
        }

        self.logger.info(
            f"知识图谱构建完成: {stats['total_nodes']} 节点, "
            f"{stats['total_edges']} 边, "
            f"{stats['connected_components']} 连通分量"
        )

        return result

    def _generate_node_id(self, label: str, node_type: str) -> str:
        """生成稳定的节点 ID"""
        key = f"{node_type}:{label}"
        return hashlib.md5(key.encode()).hexdigest()[:12]

    def _resolve_entity(self, text: str, entity_type: str,
                        entity_id_map: Dict, graph: KnowledgeGraph,
                        config: Any) -> str:
        """实体消歧"""
        node_id = self._generate_node_id(text, entity_type)

        # 检查是否已存在
        if node_id in graph.nodes:
            return node_id

        # 简单的字符串相似度消歧
        if config.auto_merge:
            for existing_text, existing_id in entity_id_map.items():
                if existing_id == node_id:
                    continue

                # 完全包含关系
                if (text in existing_text or existing_text in text) and                    len(text) >= 2 and len(existing_text) >= 2:
                    # 检查类型兼容
                    existing_node = graph.get_node(existing_id)
                    if existing_node and existing_node.node_type == entity_type:
                        return existing_id

        return node_id

    def query_entity(self, entity_name: str) -> Optional[Dict]:
        """查询实体"""
        if not self._graph:
            return None

        for node in self._graph.nodes.values():
            if node.label == entity_name:
                neighbors = self._graph.get_neighbors(node.node_id)
                return {
                    "entity": node.to_dict(),
                    "neighbors": [n.to_dict() for n in neighbors[:20]],
                    "edges": [
                        e.to_dict() for e in self._graph.get_edges(source_id=node.node_id)
                    ][:20],
                }
        return None

    def search(self, query: str, limit: int = 10) -> List[Dict]:
        """搜索实体"""
        if not self._graph:
            return []

        results = []
        query_lower = query.lower()
        for node in self._graph.nodes.values():
            if query_lower in node.label.lower():
                results.append(node.to_dict())
                if len(results) >= limit:
                    break
        return results
