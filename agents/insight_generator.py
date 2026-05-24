"""
CORTEX Agent #8: InsightGenerator — 洞察生成

职责:
- 跨文档模式发现
- 趋势分析
- 异常检测
- 统计摘要
- 可视化数据准备
- 行动建议生成
"""

import math
import time
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict, Counter

from .agent_base import BaseAgent

logger = logging.getLogger("cortex.agent.insight")


@dataclass
class Insight:
    """洞察"""
    insight_type: str  # pattern / trend / anomaly / summary / recommendation
    title: str
    description: str
    confidence: float
    importance: str  # high / medium / low
    evidence: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    related_entities: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "type": self.insight_type,
            "title": self.title,
            "description": self.description,
            "confidence": round(self.confidence, 3),
            "importance": self.importance,
            "evidence_count": len(self.evidence),
            "metrics": self.metrics,
            "related_entities": self.related_entities[:10],
        }


class InsightGenerator(BaseAgent):
    """
    洞察生成 Agent

    从知识图谱和分析结果中发现:
    - 实体分布模式
    - 关系网络模式
    - 数值趋势
    - 异常值
    - 关键发现
    - 行动建议
    """

    def __init__(self):
        super().__init__(
            name="InsightGenerator",
            description="跨文档洞察·趋势·异常·模式发现·行动建议"
        )

    async def execute(self, context_bus: Any, config: Any) -> List[Dict]:
        """执行洞察生成"""
        start_time = time.time()
        insights = []

        # 获取分析数据
        all_entities = context_bus.get("all_entities", [])
        all_relations = context_bus.get("all_relations", [])
        nlu_results = context_bus.get("nlu_results", [])
        kg_data = context_bus.get("knowledge_graph", {})
        entity_summary = context_bus.get("entity_summary", {})
        relation_summary = context_bus.get("relation_summary", {})

        # 1. 实体分布洞察
        insights.extend(self._entity_distribution_insights(all_entities, entity_summary))

        # 2. 关系网络洞察
        insights.extend(self._relation_network_insights(all_relations, relation_summary))

        # 3. 文档类型洞察
        insights.extend(self._document_type_insights(nlu_results))

        # 4. 数值洞察（金额、日期等）
        insights.extend(self._numerical_insights(all_entities))

        # 5. 知识图谱洞察
        if kg_data:
            insights.extend(self._knowledge_graph_insights(kg_data))

        # 6. 跨文档关联洞察
        insights.extend(self._cross_document_insights(all_entities, all_relations))

        # 7. 生成行动建议
        recommendations = self._generate_recommendations(insights)
        insights.extend(recommendations)

        # 按重要性排序
        importance_order = {"high": 0, "medium": 1, "low": 2}
        insights.sort(key=lambda x: importance_order.get(x.importance, 3))

        # 存储到上下文
        insight_dicts = [i.to_dict() for i in insights]
        context_bus.set("insights", insight_dicts, source=self.name)

        duration_ms = (time.time() - start_time) * 1000
        self.logger.info(f"生成 {len(insights)} 条洞察 ({duration_ms:.0f}ms)")

        return insight_dicts

    def _entity_distribution_insights(self, entities: List[Dict],
                                       summary: Dict) -> List[Insight]:
        """实体分布洞察"""
        insights = []

        by_type = summary.get("by_type", {})
        if not by_type:
            return insights

        total = sum(by_type.values())

        # 主导实体类型
        dominant_type = max(by_type, key=by_type.get)
        dominant_pct = by_type[dominant_type] / total * 100

        if dominant_pct > 50:
            insights.append(Insight(
                insight_type="pattern",
                title=f"实体类型集中: {dominant_type}",
                description=f"{dominant_type} 占全部实体的 {dominant_pct:.1f}%，文档明显偏向该类型",
                confidence=0.85,
                importance="medium",
                metrics={"type": dominant_type, "percentage": dominant_pct},
            ))

        # 高频实体
        entity_counts = Counter(e.get("text", "") for e in entities)
        top_entities = entity_counts.most_common(5)

        if top_entities:
            insights.append(Insight(
                insight_type="summary",
                title="高频实体",
                description=f"最常出现的实体: {', '.join(e[0] for e in top_entities[:3])}",
                confidence=0.90,
                importance="high",
                metrics={"top_entities": dict(top_entities)},
                related_entities=[e[0] for e in top_entities],
            ))

        return insights

    def _relation_network_insights(self, relations: List[Dict],
                                    summary: Dict) -> List[Insight]:
        """关系网络洞察"""
        insights = []

        by_type = summary.get("by_type", {})
        if not by_type:
            return insights

        total = sum(by_type.values())

        # 主要关系类型
        dominant_rel = max(by_type, key=by_type.get)
        insights.append(Insight(
            insight_type="pattern",
            title=f"主要关系类型: {dominant_rel}",
            description=f"文档中 {dominant_rel} 关系最常见 ({by_type[dominant_rel]} 条，占 {by_type[dominant_rel]/total*100:.1f}%)",
            confidence=0.85,
            importance="medium",
            metrics={"relation_type": dominant_rel, "count": by_type[dominant_rel]},
        ))

        # 跨文档关系
        cross_doc_count = summary.get("cross_document_relations", 0)
        if cross_doc_count > 0:
            insights.append(Insight(
                insight_type="pattern",
                title=f"跨文档关联: {cross_doc_count} 条",
                description=f"发现 {cross_doc_count} 条跨文档实体关联，文档之间存在主题交叉",
                confidence=0.75,
                importance="medium",
                metrics={"cross_doc_relations": cross_doc_count},
            ))

        return insights

    def _document_type_insights(self, nlu_results: List[Dict]) -> List[Insight]:
        """文档类型洞察"""
        insights = []

        categories = Counter(r.get("category", "其他") for r in nlu_results)
        if not categories:
            return insights

        # 文档类型分布
        insights.append(Insight(
            insight_type="summary",
            title="文档类型分布",
            description=f"共 {len(nlu_results)} 份文档，类型: {', '.join(f'{k}({v})' for k, v in categories.most_common())}",
            confidence=0.95,
            importance="high",
            metrics={"categories": dict(categories)},
        ))

        # 情感倾向
        sentiments = [r.get("sentiment", {}) for r in nlu_results if "sentiment" in r]
        if sentiments:
            avg_positive = sum(s.get("positive", 0) for s in sentiments) / len(sentiments)
            avg_negative = sum(s.get("negative", 0) for s in sentiments) / len(sentiments)

            if avg_negative > 0.4:
                insights.append(Insight(
                    insight_type="anomaly",
                    title="文档整体情感偏负面",
                    description=f"平均负面情感得分 {avg_negative:.2f}，可能需要关注风险因素",
                    confidence=0.70,
                    importance="high",
                    metrics={"avg_negative": avg_negative},
                ))

        return insights

    def _numerical_insights(self, entities: List[Dict]) -> List[Insight]:
        """数值洞察"""
        insights = []

        # 金额统计
        money_entities = [e for e in entities if e.get("type") == "MONEY"]
        if money_entities:
            amounts = []
            for e in money_entities:
                normalized = e.get("normalized", "")
                try:
                    amount = float(normalized.replace("元", "").replace(",", ""))
                    amounts.append(amount)
                except ValueError:
                    continue

            if amounts:
                total = sum(amounts)
                avg = total / len(amounts)
                max_amount = max(amounts)

                insights.append(Insight(
                    insight_type="summary",
                    title="金额统计",
                    description=f"共 {len(amounts)} 笔金额，总计 {total:,.2f} 元，最大单笔 {max_amount:,.2f} 元",
                    confidence=0.90,
                    importance="high",
                    metrics={
                        "total": total,
                        "average": avg,
                        "max": max_amount,
                        "count": len(amounts),
                    },
                ))

        # 日期统计
        date_entities = [e for e in entities if e.get("type") == "DATE"]
        if date_entities:
            insights.append(Insight(
                insight_type="summary",
                title="时间线",
                description=f"共 {len(date_entities)} 个时间点，文档涉及时间跨度分析",
                confidence=0.85,
                importance="medium",
                metrics={"date_count": len(date_entities)},
            ))

        return insights

    def _knowledge_graph_insights(self, kg_data: Dict) -> List[Insight]:
        """知识图谱洞察"""
        insights = []

        stats = kg_data.get("statistics", {})
        nodes = stats.get("total_nodes", 0)
        edges = stats.get("total_edges", 0)
        components = stats.get("connected_components", 0)
        avg_degree = stats.get("avg_degree", 0)

        if nodes > 0:
            insights.append(Insight(
                insight_type="summary",
                title="知识图谱概览",
                description=f"图谱包含 {nodes} 个实体、{edges} 条关系，{components} 个连通分量，平均度 {avg_degree}",
                confidence=0.95,
                importance="high",
                metrics=stats,
            ))

            # 孤立节点
            if components > nodes * 0.3:
                insights.append(Insight(
                    insight_type="anomaly",
                    title="孤立实体较多",
                    description=f"{components} 个连通分量表明存在较多孤立实体，可能需要补充关联信息",
                    confidence=0.70,
                    importance="medium",
                ))

        return insights

    def _cross_document_insights(self, entities: List[Dict],
                                  relations: List[Dict]) -> List[Insight]:
        """跨文档关联洞察"""
        insights = []

        # 按文档分组
        doc_entities: Dict[str, Set[str]] = defaultdict(set)
        for e in entities:
            doc_entities[e.get("source", "")].add(e.get("text", ""))

        # 计算文档间重叠
        docs = list(doc_entities.keys())
        if len(docs) >= 2:
            overlaps = []
            for i in range(len(docs)):
                for j in range(i + 1, len(docs)):
                    shared = doc_entities[docs[i]] & doc_entities[docs[j]]
                    if shared:
                        overlaps.append((docs[i], docs[j], shared))

            if overlaps:
                max_overlap = max(overlaps, key=lambda x: len(x[2]))
                insights.append(Insight(
                    insight_type="pattern",
                    title="文档间主题交叉",
                    description=f"文档间共享 {sum(len(o[2]) for o in overlaps)} 个实体，最强关联在 {max_overlap[0]} 与 {max_overlap[1]} 之间",
                    confidence=0.80,
                    importance="medium",
                    related_entities=list(max_overlap[2])[:5],
                ))

        return insights

    def _generate_recommendations(self, insights: List[Insight]) -> List[Insight]:
        """基于洞察生成行动建议"""
        recommendations = []

        # 检查是否有异常
        anomalies = [i for i in insights if i.insight_type == "anomaly"]
        if anomalies:
            recommendations.append(Insight(
                insight_type="recommendation",
                title="需要关注的异常",
                description=f"发现 {len(anomalies)} 个异常点，建议优先处理高重要性异常",
                confidence=0.80,
                importance="high",
                metrics={"anomaly_count": len(anomalies)},
            ))

        # 检查金额
        for insight in insights:
            if "金额" in insight.title and insight.insight_type == "summary":
                total = insight.metrics.get("total", 0)
                if total > 1000000:
                    recommendations.append(Insight(
                        insight_type="recommendation",
                        title="大额交易提醒",
                        description=f"总金额 {total:,.2f} 元，建议核实合同条款和付款条件",
                        confidence=0.85,
                        importance="high",
                    ))

        return recommendations
