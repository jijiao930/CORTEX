"""
CORTEX Agent #6: RelationExtractor — 实体关系抽取

职责:
- 实体间关系识别
- 关系类型分类: 归属、因果、时序、合同、雇佣
- 关系置信度评估
- 三元组生成 (主体-关系-客体)
- 跨文档关系链接
"""

import re
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from .agent_base import BaseAgent

logger = logging.getLogger("cortex.agent.relation")


@dataclass
class Relation:
    """实体关系"""
    subject: str
    subject_type: str
    predicate: str
    obj: str
    object_type: str
    confidence: float
    evidence: str  # 原文证据
    source_file: str
    is_cross_doc: bool = False

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "subject_type": self.subject_type,
            "predicate": self.predicate,
            "object": self.obj,
            "object_type": self.object_type,
            "confidence": round(self.confidence, 3),
            "evidence": self.evidence[:150],
            "source": self.source_file,
            "is_cross_doc": self.is_cross_doc,
        }

    @property
    def triple(self) -> Tuple[str, str, str]:
        return (self.subject, self.predicate, self.obj)


# 关系模式定义
RELATION_PATTERNS = {
    "归属": {
        "patterns": [
            r"(.{2,10})属于(.{2,20})",
            r"(.{2,10})是(.{2,20})的",
            r"(.{2,10})隶属于(.{2,20})",
        ],
        "subject_types": ["ORG", "PERSON"],
        "object_types": ["ORG", "LOCATION"],
        "confidence": 0.85,
    },
    "雇佣": {
        "patterns": [
            r"(.{2,10})在(.{2,20})工作",
            r"(.{2,10})受雇于(.{2,20})",
            r"(.{2,20})聘[请用任](.{2,10})",
        ],
        "subject_types": ["PERSON"],
        "object_types": ["ORG"],
        "confidence": 0.80,
    },
    "签署": {
        "patterns": [
            r"(.{2,10})签[署订](.{2,20})",
            r"(.{2,20})由(.{2,10})签[署订]",
        ],
        "subject_types": ["PERSON", "ORG"],
        "object_types": ["DOCUMENT"],
        "confidence": 0.90,
    },
    "金额": {
        "patterns": [
            r"(.{2,20})(?:金额|费用|价格|总价)(?:为|:|：)(.{2,20})",
            r"(.{2,20})(?:支付|缴纳|收到)(.{2,20}元)",
        ],
        "subject_types": ["ORG", "PERSON", "TERM"],
        "object_types": ["MONEY"],
        "confidence": 0.85,
    },
    "时间": {
        "patterns": [
            r"(.{2,20})(?:于|在)(.{2,20}?)(?:开始|结束|生效|终止)",
            r"(.{2,20})(?:期限|有效期)(?:为|:|：)(.{2,20})",
        ],
        "subject_types": ["TERM", "EVENT"],
        "object_types": ["DATE", "TERM"],
        "confidence": 0.80,
    },
    "因果": {
        "patterns": [
            r"由于(.{5,30})[，,]因此(.{5,30})",
            r"因为(.{5,30})[，,]所以(.{5,30})",
            r"(.{5,30})导致(.{5,30})",
        ],
        "subject_types": ["EVENT"],
        "object_types": ["EVENT"],
        "confidence": 0.75,
    },
    "包含": {
        "patterns": [
            r"(.{2,20})包括(.{2,40})",
            r"(.{2,20})含有(.{2,40})",
            r"(.{2,20})涵盖(.{2,40})",
        ],
        "subject_types": ["ORG", "TERM"],
        "object_types": ["TERM", "PRODUCT"],
        "confidence": 0.80,
    },
}


class RelationExtractor(BaseAgent):
    """
    关系抽取 Agent

    方法:
    1. 基于模式匹配的关系抽取
    2. 基于依存句法的关系抽取（简化版）
    3. 基于窗口共现的关系推断
    4. 跨文档关系链接
    """

    def __init__(self):
        super().__init__(
            name="RelationExtractor",
            description="实体关系抽取·因果/归属/时序关系·三元组生成"
        )
        self._compiled_patterns = self._compile_relation_patterns()

    def _compile_relation_patterns(self) -> Dict:
        """编译关系模式"""
        compiled = {}
        for rel_type, config in RELATION_PATTERNS.items():
            compiled[rel_type] = {
                "patterns": [re.compile(p) for p in config["patterns"]],
                "subject_types": config["subject_types"],
                "object_types": config["object_types"],
                "base_confidence": config["confidence"],
            }
        return compiled

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行关系抽取"""
        documents = context_bus.get("documents", [])
        all_relations = []
        all_triples = []

        for doc_meta in documents:
            file_path = doc_meta["file_path"]
            stem = file_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]

            text = context_bus.get(f"text_{stem}", "")
            entities_data = context_bus.get(f"entities_{stem}", [])

            if not text:
                continue

            # 构建实体索引
            entity_index = self._build_entity_index(entities_data)

            try:
                # 模式匹配关系
                relations = self._extract_pattern_relations(
                    text, entity_index, file_path
                )

                # 共现关系
                cooccurrence_rels = self._extract_cooccurrence_relations(
                    text, entities_data, file_path
                )
                relations.extend(cooccurrence_rels)

                all_relations.extend(relations)
                all_triples.extend([r.triple for r in relations])

                context_bus.set(f"relations_{stem}",
                              [r.to_dict() for r in relations],
                              source=self.name)

            except Exception as e:
                self.logger.error(f"关系抽取失败: {file_path} - {e}")

        # 跨文档关系链接
        cross_doc_relations = self._link_cross_document_relations(
            all_entities=context_bus.get("all_entities", []),
            all_relations=all_relations,
        )
        all_relations.extend(cross_doc_relations)

        # 按关系类型统计
        type_stats = defaultdict(int)
        for r in all_relations:
            type_stats[r.predicate] += 1

        summary = {
            "total_relations": len(all_relations),
            "total_triples": len(set(all_triples)),
            "by_type": dict(type_stats),
            "cross_document_relations": len(cross_doc_relations),
            "top_relations": [r.to_dict() for r in all_relations[:50]],
        }

        context_bus.set("all_relations", [r.to_dict() for r in all_relations],
                        source=self.name)
        context_bus.set("all_triples", all_triples, source=self.name)
        context_bus.set("relation_summary", summary, source=self.name)

        return summary

    def _build_entity_index(self, entities_data: List[Dict]) -> Dict[str, List[Dict]]:
        """构建实体文本索引"""
        index = defaultdict(list)
        for e in entities_data:
            text = e.get("text", "")
            if text:
                index[text].append(e)
        return dict(index)

    def _extract_pattern_relations(self, text: str, entity_index: Dict,
                                   source_file: str) -> List[Relation]:
        """基于模式的关系抽取"""
        relations = []

        for rel_type, config in self._compiled_patterns.items():
            for pattern in config["patterns"]:
                for match in pattern.finditer(text):
                    groups = match.groups()
                    if len(groups) < 2:
                        continue

                    subject = groups[0].strip()
                    obj = groups[1].strip()

                    # 验证实体类型（如果在索引中）
                    subject_type = self._infer_type(subject, entity_index,
                                                    config["subject_types"])
                    object_type = self._infer_type(obj, entity_index,
                                                   config["object_types"])

                    # 上下文证据
                    ctx_start = max(0, match.start() - 20)
                    ctx_end = min(len(text), match.end() + 20)
                    evidence = text[ctx_start:ctx_end]

                    relations.append(Relation(
                        subject=subject,
                        subject_type=subject_type,
                        predicate=rel_type,
                        obj=obj,
                        object_type=object_type,
                        confidence=config["base_confidence"],
                        evidence=evidence,
                        source_file=source_file,
                    ))

        return relations

    def _extract_cooccurrence_relations(self, text: str, entities_data: List[Dict],
                                         source_file: str, window: int = 100) -> List[Relation]:
        """基于窗口共现的关系抽取"""
        relations = []

        # 按位置排序实体
        positioned = [
            (e.get("text", ""), e.get("type", "UNKNOWN"), e.get("confidence", 0))
            for e in entities_data
        ]

        # 窗口共现
        for i, (e1_text, e1_type, e1_conf) in enumerate(positioned):
            for j in range(i + 1, min(i + 5, len(positioned))):
                e2_text, e2_type, e2_conf = positioned[j]

                if e1_text == e2_text:
                    continue

                # 检查文本中的共现距离
                pos1 = text.find(e1_text)
                pos2 = text.find(e2_text, pos1)

                if pos1 >= 0 and pos2 >= 0 and (pos2 - pos1) < window:
                    # 推断关系
                    predicate = self._infer_relation_type(e1_type, e2_type)

                    relations.append(Relation(
                        subject=e1_text,
                        subject_type=e1_type,
                        predicate=predicate,
                        obj=e2_text,
                        object_type=e2_type,
                        confidence=0.60,
                        evidence=text[pos1:pos2 + len(e2_text)][:150],
                        source_file=source_file,
                    ))

        return relations

    def _link_cross_document_relations(self, all_entities: List[Dict],
                                        all_relations: List[Relation]) -> List[Relation]:
        """跨文档关系链接"""
        cross_relations = []

        # 按实体名分组
        entity_docs: Dict[str, Set[str]] = defaultdict(set)
        for e in all_entities:
            entity_docs[e.get("text", "")].add(e.get("source", ""))

        # 找出在多个文档中出现的实体
        shared_entities = {
            name: docs for name, docs in entity_docs.items()
            if len(docs) > 1
        }

        # 为共享实体创建跨文档关系
        entities_list = list(shared_entities.keys())
        for i in range(len(entities_list)):
            for j in range(i + 1, min(i + 3, len(entities_list))):
                e1 = entities_list[i]
                e2 = entities_list[j]

                # 检查是否已有直接关系
                has_direct = any(
                    (r.subject == e1 and r.obj == e2) or
                    (r.subject == e2 and r.obj == e1)
                    for r in all_relations
                )

                if not has_direct:
                    cross_relations.append(Relation(
                        subject=e1,
                        subject_type="ENTITY",
                        predicate="关联",
                        obj=e2,
                        object_type="ENTITY",
                        confidence=0.50,
                        evidence=f"跨文档共现: {shared_entities[e1]} & {shared_entities[e2]}",
                        source_file="cross_document",
                        is_cross_doc=True,
                    ))

        return cross_relations

    def _infer_type(self, text: str, entity_index: Dict,
                    expected_types: List[str]) -> str:
        """推断实体类型"""
        if text in entity_index:
            return entity_index[text][0].get("type", expected_types[0] if expected_types else "UNKNOWN")
        return expected_types[0] if expected_types else "UNKNOWN"

    def _infer_relation_type(self, type1: str, type2: str) -> str:
        """推断关系类型"""
        type_pair = (type1, type2)
        mapping = {
            ("PERSON", "ORG"): "隶属于",
            ("ORG", "ORG"): "合作",
            ("PERSON", "PERSON"): "关联",
            ("ORG", "LOCATION"): "位于",
            ("PERSON", "LOCATION"): "所在地",
            ("ORG", "MONEY"): "涉及金额",
            ("PERSON", "DATE"): "相关时间",
        }
        return mapping.get(type_pair, "关联")
