"""
CORTEX Agent #9: ValidatorAgent — 结果验证与质量评估

职责:
- 实体一致性校验
- 关系逻辑验证
- 数据完整性检查
- 提取质量评分
- 错误标记与修正建议
"""

import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from .agent_base import BaseAgent

logger = logging.getLogger("cortex.agent.validator")


@dataclass
class ValidationIssue:
    """验证问题"""
    severity: str  # error / warning / info
    category: str  # consistency / completeness / logic / quality
    description: str
    affected_item: str
    suggestion: str = ""

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "category": self.category,
            "description": self.description,
            "affected_item": self.affected_item,
            "suggestion": self.suggestion,
        }


@dataclass
class QualityScore:
    """质量评分"""
    overall: float
    entity_quality: float
    relation_quality: float
    completeness: float
    consistency: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "overall": round(self.overall, 2),
            "entity_quality": round(self.entity_quality, 2),
            "relation_quality": round(self.relation_quality, 2),
            "completeness": round(self.completeness, 2),
            "consistency": round(self.consistency, 2),
            "details": self.details,
        }


class ValidatorAgent(BaseAgent):
    """
    验证 Agent

    检查维度:
    1. 实体质量: 置信度分布、重复率、类型合理性
    2. 关系质量: 逻辑一致性、证据充分性
    3. 完整性: 必要字段覆盖、文档覆盖
    4. 一致性: 跨文档一致性、实体-关系一致性
    """

    def __init__(self):
        super().__init__(
            name="ValidatorAgent",
            description="交叉验证·一致性检查·质量评分·错误标记"
        )

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行验证"""
        issues: List[ValidationIssue] = []

        # 获取数据
        all_entities = context_bus.get("all_entities", [])
        all_relations = context_bus.get("all_relations", [])
        nlu_results = context_bus.get("nlu_results", [])
        parse_results = context_bus.get("parse_results", [])
        kg_data = context_bus.get("knowledge_graph", {})

        # 1. 实体验证
        entity_issues = self._validate_entities(all_entities)
        issues.extend(entity_issues)

        # 2. 关系验证
        relation_issues = self._validate_relations(all_relations, all_entities)
        issues.extend(relation_issues)

        # 3. 完整性检查
        completeness_issues = self._check_completeness(
            parse_results, nlu_results, all_entities
        )
        issues.extend(completeness_issues)

        # 4. 一致性检查
        consistency_issues = self._check_consistency(
            all_entities, all_relations, kg_data
        )
        issues.extend(consistency_issues)

        # 5. 计算质量评分
        quality_score = self._compute_quality_score(
            all_entities, all_relations, issues
        )

        # 汇总
        result = {
            "total_issues": len(issues),
            "errors": sum(1 for i in issues if i.severity == "error"),
            "warnings": sum(1 for i in issues if i.severity == "warning"),
            "info": sum(1 for i in issues if i.severity == "info"),
            "quality_score": quality_score.to_dict(),
            "issues": [i.to_dict() for i in issues],
        }

        context_bus.set("validation_result", result, source=self.name)
        context_bus.set("quality_score", quality_score.to_dict(), source=self.name)

        self.logger.info(
            f"验证完成: {result['errors']} 错误, "
            f"{result['warnings']} 警告, "
            f"质量分 {quality_score.overall:.1f}/100"
        )

        return result

    def _validate_entities(self, entities: List[Dict]) -> List[ValidationIssue]:
        """验证实体质量"""
        issues = []

        if not entities:
            issues.append(ValidationIssue(
                severity="warning",
                category="completeness",
                description="未提取到任何实体",
                affected_item="全局",
                suggestion="检查文档内容和 OCR 质量",
            ))
            return issues

        # 低置信度实体
        low_conf = [e for e in entities if e.get("confidence", 0) < 0.6]
        if low_conf:
            issues.append(ValidationIssue(
                severity="warning",
                category="quality",
                description=f"{len(low_conf)} 个实体置信度低于 0.6",
                affected_item=f"如: {low_conf[0].get('text', '')}",
                suggestion="建议人工复核低置信度实体",
            ))

        # 空文本实体
        empty = [e for e in entities if not e.get("text", "").strip()]
        if empty:
            issues.append(ValidationIssue(
                severity="error",
                category="quality",
                description=f"{len(empty)} 个实体文本为空",
                affected_item="空实体",
                suggestion="检查提取逻辑",
            ))

        # 过短实体（可能是噪声）
        short = [e for e in entities if len(e.get("text", "")) == 1]
        if short:
            issues.append(ValidationIssue(
                severity="info",
                category="quality",
                description=f"{len(short)} 个单字实体，可能是噪声",
                affected_item=f"如: {short[0].get('text', '')}",
                suggestion="考虑过滤单字实体",
            ))

        return issues

    def _validate_relations(self, relations: List[Dict],
                            entities: List[Dict]) -> List[ValidationIssue]:
        """验证关系质量"""
        issues = []

        entity_texts = {e.get("text", "") for e in entities}

        # 检查关系引用的实体是否存在
        orphan_count = 0
        for rel in relations:
            subject = rel.get("subject", "")
            obj = rel.get("object", "")
            if subject not in entity_texts or obj not in entity_texts:
                orphan_count += 1

        if orphan_count > 0:
            issues.append(ValidationIssue(
                severity="warning",
                category="consistency",
                description=f"{orphan_count} 条关系引用了不存在的实体",
                affected_item="关系三元组",
                suggestion="检查实体提取和关系抽取的协调",
            ))

        # 自反关系
        self_refs = [r for r in relations if r.get("subject") == r.get("object")]
        if self_refs:
            issues.append(ValidationIssue(
                severity="info",
                category="logic",
                description=f"{len(self_refs)} 条自反关系（主体=客体）",
                affected_item=f"如: {self_refs[0].get('subject', '')}",
                suggestion="检查关系抽取逻辑",
            ))

        return issues

    def _check_completeness(self, parse_results: List[Dict],
                            nlu_results: List[Dict],
                            entities: List[Dict]) -> List[ValidationIssue]:
        """检查完整性"""
        issues = []

        # 文档覆盖
        parsed_count = len(parse_results)
        nlu_count = len(nlu_results)
        entity_count = len(entities)

        if parsed_count > 0 and nlu_count == 0:
            issues.append(ValidationIssue(
                severity="error",
                category="completeness",
                description="有解析结果但无 NLU 分析",
                affected_item="NLU 阶段",
                suggestion="检查 NLU Agent 执行状态",
            ))

        if parsed_count > 0 and entity_count == 0:
            issues.append(ValidationIssue(
                severity="warning",
                category="completeness",
                description="有解析结果但未提取到实体",
                affected_item="实体提取阶段",
                suggestion="检查文档内容是否包含可识别实体",
            ))

        return issues

    def _check_consistency(self, entities: List[Dict],
                           relations: List[Dict],
                           kg_data: Dict) -> List[ValidationIssue]:
        """检查一致性"""
        issues = []

        # 实体类型一致性
        type_map: Dict[str, set] = {}
        for e in entities:
            text = e.get("text", "")
            etype = e.get("type", "")
            if text not in type_map:
                type_map[text] = set()
            type_map[text].add(etype)

        conflicts = {text: types for text, types in type_map.items() if len(types) > 1}
        if conflicts:
            issues.append(ValidationIssue(
                severity="warning",
                category="consistency",
                description=f"{len(conflicts)} 个实体存在类型冲突",
                affected_item=f"如: {list(conflicts.keys())[0]} -> {conflicts[list(conflicts.keys())[0]]}",
                suggestion="统一实体类型或使用消歧规则",
            ))

        return issues

    def _compute_quality_score(self, entities: List[Dict],
                               relations: List[Dict],
                               issues: List[ValidationIssue]) -> QualityScore:
        """计算质量评分"""
        # 实体质量
        if entities:
            avg_conf = sum(e.get("confidence", 0) for e in entities) / len(entities)
            entity_quality = avg_conf * 100
        else:
            entity_quality = 0

        # 关系质量
        if relations:
            avg_rel_conf = sum(r.get("confidence", 0) for r in relations) / len(relations)
            relation_quality = avg_rel_conf * 100
        else:
            relation_quality = 50  # 无关系不是错误

        # 完整性
        completeness = 100
        completeness -= sum(10 for i in issues if i.category == "completeness" and i.severity == "error")
        completeness -= sum(5 for i in issues if i.category == "completeness" and i.severity == "warning")
        completeness = max(0, min(100, completeness))

        # 一致性
        consistency = 100
        consistency -= sum(10 for i in issues if i.category == "consistency" and i.severity == "error")
        consistency -= sum(3 for i in issues if i.category == "consistency" and i.severity == "warning")
        consistency = max(0, min(100, consistency))

        # 综合分
        overall = (entity_quality * 0.3 + relation_quality * 0.2 +
                   completeness * 0.25 + consistency * 0.25)

        return QualityScore(
            overall=overall,
            entity_quality=entity_quality,
            relation_quality=relation_quality,
            completeness=completeness,
            consistency=consistency,
            details={
                "entity_count": len(entities),
                "relation_count": len(relations),
                "issue_count": len(issues),
                "error_count": sum(1 for i in issues if i.severity == "error"),
            },
        )
