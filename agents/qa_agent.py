"""
CORTEX Agent #11: Q&AAgent — 知识问答

职责:
- 自然语言问题理解
- 知识图谱查询
- 实体查找与匹配
- 答案生成与引用溯源
- 多轮对话支持
"""

import re
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .agent_base import BaseAgent

logger = logging.getLogger("cortex.agent.qa")


@dataclass
class QAResult:
    """问答结果"""
    question: str
    answer: str
    confidence: float
    sources: List[Dict]
    related_entities: List[str]
    query_type: str  # entity_lookup / relation_query / aggregation / general

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": round(self.confidence, 3),
            "sources_count": len(self.sources),
            "sources": self.sources[:5],
            "related_entities": self.related_entities[:10],
            "query_type": self.query_type,
        }


class QAAgent(BaseAgent):
    """
    知识问答 Agent

    支持的问题类型:
    1. 实体查找: "XX是谁？" / "XX公司在哪里？"
    2. 关系查询: "XX和YY什么关系？"
    3. 聚合查询: "总金额是多少？" / "有多少份合同？"
    4. 列举查询: "列出所有XX类型的实体"
    5. 比较查询: "哪个更大/更多？"
    """

    def __init__(self):
        super().__init__(
            name="Q&AAgent",
            description="自然语言问答·图谱查询·引用溯源"
        )
        self._question_patterns = self._compile_qa_patterns()

    def _compile_qa_patterns(self) -> Dict:
        """编译问题模式"""
        return {
            "entity_lookup": [
                re.compile(r"(.{2,10})是(谁|什么|哪个|怎样的)"),
                re.compile(r"(谁|什么人)是(.{2,10})"),
                re.compile(r"(.{2,10})的(信息|详情|资料)"),
            ],
            "relation_query": [
                re.compile(r"(.{2,10})和(.{2,10})(什么关系|有什么关系|之间)"),
                re.compile(r"(.{2,10})(属于|隶属于|在|位于)(.{2,10})"),
            ],
            "aggregation": [
                re.compile(r"(总共|一共|总计|共有)(多少|几个)"),
                re.compile(r"(总金额|总额|总计|平均)(是多少|多少|为多少)"),
                re.compile(r"(哪些|有多少)(.{2,10})"),
            ],
            "listing": [
                re.compile(r"(列出|列举|展示)(所有|全部)(.{2,10})"),
                re.compile(r"(.{2,10})有(哪些|什么|多少)(.{2,10})"),
            ],
        }

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行问答"""
        query = context_bus.get("query", "")
        if not query:
            return {"status": "no_query", "answer": None}

        # 获取知识库数据
        all_entities = context_bus.get("all_entities", [])
        all_relations = context_bus.get("all_relations", [])
        kg_data = context_bus.get("knowledge_graph", {})
        nlu_results = context_bus.get("nlu_results", [])
        entity_id_map = context_bus.get("entity_id_map", {})

        # 理解问题
        query_type = self._classify_question(query)

        # 根据问题类型查询
        if query_type == "entity_lookup":
            result = self._answer_entity_lookup(query, all_entities, all_relations, kg_data)
        elif query_type == "relation_query":
            result = self._answer_relation_query(query, all_relations, entity_id_map)
        elif query_type == "aggregation":
            result = self._answer_aggregation(query, all_entities, all_relations, nlu_results)
        elif query_type == "listing":
            result = self._answer_listing(query, all_entities)
        else:
            result = self._answer_general(query, all_entities, all_relations, kg_data)

        context_bus.set("qa_result", result.to_dict(), source=self.name)
        return result.to_dict()

    def _classify_question(self, question: str) -> str:
        """问题分类"""
        for qtype, patterns in self._question_patterns.items():
            for pattern in patterns:
                if pattern.search(question):
                    return qtype
        return "general"

    def _answer_entity_lookup(self, question: str, entities: List[Dict],
                               relations: List[Dict], kg_data: Dict) -> QAResult:
        """实体查找回答"""
        # 提取问题中的实体
        mentioned = self._extract_mentioned_entities(question, entities)

        if not mentioned:
            return QAResult(
                question=question,
                answer="抱歉，未在问题中识别到已知实体。",
                confidence=0.3,
                sources=[],
                related_entities=[],
                query_type="entity_lookup",
            )

        entity = mentioned[0]
        entity_text = entity.get("text", "")

        # 收集实体信息
        related_rels = [
            r for r in relations
            if r.get("subject") == entity_text or r.get("object") == entity_text
        ]

        # 构建回答
        answer_parts = [f"**{entity_text}** 是一个 {entity.get('type', '未知')} 类型的实体。"]

        if entity.get("normalized"):
            answer_parts.append(f"标准化值: {entity['normalized']}。")

        if related_rels:
            answer_parts.append("相关关系:")
            for rel in related_rels[:5]:
                answer_parts.append(
                    f"- {rel.get('subject', '')} --[{rel.get('predicate', '')}]--> {rel.get('object', '')}"
                )

        sources = [{"type": "entity", "data": entity}]
        sources.extend([{"type": "relation", "data": r} for r in related_rels[:5]])

        return QAResult(
            question=question,
            answer="\n".join(answer_parts),
            confidence=0.85,
            sources=sources,
            related_entities=[entity_text],
            query_type="entity_lookup",
        )

    def _answer_relation_query(self, question: str, relations: List[Dict],
                                entity_id_map: Dict) -> QAResult:
        """关系查询回答"""
        # 提取两个实体
        entities_in_q = []
        for text in entity_id_map:
            if text in question:
                entities_in_q.append(text)

        if len(entities_in_q) < 2:
            return QAResult(
                question=question,
                answer="需要两个实体才能查询关系，请确认实体名称。",
                confidence=0.4,
                sources=[],
                related_entities=entities_in_q,
                query_type="relation_query",
            )

        e1, e2 = entities_in_q[0], entities_in_q[1]

        # 查找关系
        matching = [
            r for r in relations
            if (r.get("subject") == e1 and r.get("object") == e2) or
               (r.get("subject") == e2 and r.get("object") == e1)
        ]

        if matching:
            rel = matching[0]
            answer = f"**{e1}** 和 **{e2}** 之间存在 **{rel.get('predicate', '关联')}** 关系。"
            if rel.get("evidence"):
                answer += f"\n证据: {rel['evidence'][:100]}"
        else:
            answer = f"未找到 **{e1}** 和 **{e2}** 之间的直接关系。"

        return QAResult(
            question=question,
            answer=answer,
            confidence=0.80 if matching else 0.50,
            sources=[{"type": "relation", "data": r} for r in matching],
            related_entities=[e1, e2],
            query_type="relation_query",
        )

    def _answer_aggregation(self, question: str, entities: List[Dict],
                             relations: List[Dict],
                             nlu_results: List[Dict]) -> QAResult:
        """聚合查询回答"""
        q_lower = question.lower()

        # 金额查询
        if "金额" in q_lower or "总额" in q_lower or "总金" in q_lower:
            money_entities = [e for e in entities if e.get("type") == "MONEY"]
            total = 0
            for e in money_entities:
                try:
                    val = float(e.get("normalized", "0").replace("元", "").replace(",", ""))
                    total += val
                except ValueError:
                    pass
            answer = f"文档中涉及的总金额为 **{total:,.2f}** 元（共 {len(money_entities)} 笔）。"
            return QAResult(
                question=question, answer=answer, confidence=0.85,
                sources=[{"type": "entity", "data": e} for e in money_entities[:5]],
                related_entities=[], query_type="aggregation",
            )

        # 数量查询
        if "多少" in q_lower or "几个" in q_lower or "多少份" in q_lower:
            if "合同" in q_lower:
                contracts = [e for e in entities if "合同" in e.get("text", "")]
                answer = f"共发现 **{len(contracts)}** 个与合同相关的实体。"
            elif "实体" in q_lower:
                answer = f"共提取 **{len(entities)}** 个实体。"
            elif "关系" in q_lower:
                answer = f"共发现 **{len(relations)}** 条关系。"
            else:
                answer = f"实体: {len(entities)}，关系: {len(relations)}，文档: {len(nlu_results)}。"
            return QAResult(
                question=question, answer=answer, confidence=0.90,
                sources=[], related_entities=[], query_type="aggregation",
            )

        return QAResult(
            question=question,
            answer="抱歉，无法理解该聚合查询。",
            confidence=0.3, sources=[], related_entities=[],
            query_type="aggregation",
        )

    def _answer_listing(self, question: str, entities: List[Dict]) -> QAResult:
        """列举查询回答"""
        q_lower = question.lower()

        # 尝试匹配实体类型
        type_map = {
            "人": "PERSON", "组织": "ORG", "公司": "ORG",
            "地点": "LOCATION", "日期": "DATE", "金额": "MONEY",
        }

        target_type = None
        for keyword, etype in type_map.items():
            if keyword in q_lower:
                target_type = etype
                break

        if target_type:
            filtered = [e for e in entities if e.get("type") == target_type]
            unique_texts = list(set(e.get("text", "") for e in filtered))
            answer = f"共 {len(unique_texts)} 个 {target_type} 类型实体:\n"
            answer += "\n".join(f"- {t}" for t in unique_texts[:20])
        else:
            unique_texts = list(set(e.get("text", "") for e in entities))
            answer = f"所有实体（共 {len(unique_texts)} 个）:\n"
            answer += "\n".join(f"- {t}" for t in unique_texts[:20])

        return QAResult(
            question=question, answer=answer, confidence=0.85,
            sources=[], related_entities=unique_texts[:10],
            query_type="listing",
        )

    def _answer_general(self, question: str, entities: List[Dict],
                        relations: List[Dict], kg_data: Dict) -> QAResult:
        """通用回答"""
        # 关键词匹配
        mentioned = self._extract_mentioned_entities(question, entities)

        if mentioned:
            entity = mentioned[0]
            answer = f"关于 **{entity.get('text', '')}**: 类型为 {entity.get('type', '未知')}。"
            related = [r for r in relations if entity.get("text", "") in (r.get("subject", ""), r.get("object", ""))]
            if related:
                answer += f"\n相关关系 {len(related)} 条。"
            return QAResult(
                question=question, answer=answer, confidence=0.70,
                sources=[{"type": "entity", "data": entity}],
                related_entities=[entity.get("text", "")],
                query_type="general",
            )

        stats = kg_data.get("statistics", {})
        answer = (
            f"知识图谱概览: {stats.get('total_nodes', 0)} 个节点, "
            f"{stats.get('total_edges', 0)} 条边。"
            f"请尝试更具体的问题，如查询特定实体或关系。"
        )

        return QAResult(
            question=question, answer=answer, confidence=0.50,
            sources=[], related_entities=[], query_type="general",
        )

    def _extract_mentioned_entities(self, question: str,
                                     entities: List[Dict]) -> List[Dict]:
        """从问题中提取提到的实体"""
        mentioned = []
        for entity in entities:
            text = entity.get("text", "")
            if len(text) >= 2 and text in question:
                mentioned.append(entity)
        # 按长度降序（优先匹配更长的实体）
        mentioned.sort(key=lambda e: len(e.get("text", "")), reverse=True)
        return mentioned
