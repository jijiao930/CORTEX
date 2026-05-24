"""
CORTEX Agent #10: ReportGenerator — 报告生成

职责:
- 结构化分析报告生成
- 执行摘要
- 详细分析（按模块）
- 可视化数据准备
- 多格式输出（JSON/Markdown/HTML）
"""

import json
import time
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from .agent_base import BaseAgent

logger = logging.getLogger("cortex.agent.report")


@dataclass
class ReportSection:
    """报告章节"""
    title: str
    content: str
    level: int = 1
    data: Optional[Dict] = None
    charts: List[Dict] = field(default_factory=list)

    def to_markdown(self) -> str:
        md = f"{'#' * self.level} {self.title}\n\n{self.content}\n"
        if self.data:
            md += f"\n```json\n{json.dumps(self.data, ensure_ascii=False, indent=2)}\n```\n"
        return md


class ReportGenerator(BaseAgent):
    """
    报告生成 Agent

    汇总所有 Agent 的分析结果，生成结构化报告:
    1. 执行摘要
    2. 文档概览
    3. 实体分析
    4. 关系分析
    5. 知识图谱
    6. 洞察发现
    7. 质量评估
    8. 行动建议
    """

    def __init__(self):
        super().__init__(
            name="ReportGenerator",
            description="结构化报告·可视化数据·摘要生成·多格式输出"
        )

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """生成分析报告"""
        start_time = time.time()

        # 收集所有分析结果
        ingestion_summary = context_bus.get("ingestion_summary", {})
        ocr_summary = context_bus.get("ocr_summary", {})
        parse_results = context_bus.get("parse_results", [])
        nlu_results = context_bus.get("nlu_results", [])
        entity_summary = context_bus.get("entity_summary", {})
        relation_summary = context_bus.get("relation_summary", {})
        kg_data = context_bus.get("knowledge_graph", {})
        insights = context_bus.get("insights", [])
        validation = context_bus.get("validation_result", {})
        quality_score = context_bus.get("quality_score", {})

        # 构建报告章节
        sections = []

        # 1. 执行摘要
        sections.append(self._build_executive_summary(
            ingestion_summary, entity_summary, relation_summary,
            insights, quality_score
        ))

        # 2. 文档概览
        sections.append(self._build_document_overview(
            ingestion_summary, parse_results, nlu_results
        ))

        # 3. 实体分析
        sections.append(self._build_entity_analysis(entity_summary, nlu_results))

        # 4. 关系分析
        sections.append(self._build_relation_analysis(relation_summary))

        # 5. 知识图谱
        sections.append(self._build_kg_section(kg_data))

        # 6. 洞察发现
        sections.append(self._build_insights_section(insights))

        # 7. 质量评估
        sections.append(self._build_quality_section(validation, quality_score))

        # 8. 行动建议
        sections.append(self._build_recommendations(insights))

        # 生成完整报告
        report = {
            "title": "CORTEX 文档智能分析报告",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sections": [s.__dict__ for s in sections],
            "markdown": "\n\n".join(s.to_markdown() for s in sections),
            "summary": self._build_summary_dict(
                ingestion_summary, entity_summary, relation_summary,
                quality_score, insights
            ),
        }

        duration_ms = (time.time() - start_time) * 1000
        report["generation_time_ms"] = round(duration_ms, 1)

        context_bus.set("report", report, source=self.name)
        self.logger.info(f"报告生成完成 ({duration_ms:.0f}ms)")

        return report

    def _build_executive_summary(self, ingestion: Dict, entity_summary: Dict,
                                  relation_summary: Dict, insights: List,
                                  quality_score: Dict) -> ReportSection:
        """执行摘要"""
        total_docs = ingestion.get("total_files", 0)
        total_entities = entity_summary.get("total_entities", 0)
        total_relations = relation_summary.get("total_relations", 0)
        quality = quality_score.get("overall", 0)
        insight_count = len(insights)
        high_insights = sum(1 for i in insights if i.get("importance") == "high")

        content = (
            f"本次分析处理了 **{total_docs}** 份文档，"
            f"提取了 **{total_entities}** 个实体和 **{total_relations}** 条关系，"
            f"生成了 **{insight_count}** 条洞察（其中 {high_insights} 条高重要性），"
            f"综合质量评分 **{quality:.1f}/100**。"
        )

        return ReportSection(
            title="执行摘要",
            content=content,
            level=1,
            data={
                "total_documents": total_docs,
                "total_entities": total_entities,
                "total_relations": total_relations,
                "quality_score": quality,
                "insight_count": insight_count,
                "high_priority_insights": high_insights,
            },
        )

    def _build_document_overview(self, ingestion: Dict,
                                  parse_results: List,
                                  nlu_results: List) -> ReportSection:
        """文档概览"""
        docs = ingestion.get("documents", [])
        categories = {}
        for nlu in nlu_results:
            cat = nlu.get("category", "其他")
            categories[cat] = categories.get(cat, 0) + 1

        content = f"处理文档 {len(docs)} 份，"
        content += f"总大小 {ingestion.get('total_size_mb', 0):.1f} MB。"
        if categories:
            content += f" 文档类型: {', '.join(f'{k}({v})' for k, v in categories.items())}。"

        return ReportSection(
            title="文档概览",
            content=content,
            level=2,
            data={
                "documents": [d.get("file_name", "") for d in docs],
                "categories": categories,
                "total_size_mb": ingestion.get("total_size_mb", 0),
                "ocr_files": ingestion.get("requires_ocr_count", 0),
            },
        )

    def _build_entity_analysis(self, entity_summary: Dict,
                                nlu_results: List) -> ReportSection:
        """实体分析"""
        by_type = entity_summary.get("by_type", {})
        total = entity_summary.get("total_entities", 0)

        content = f"共提取 **{total}** 个实体。"
        if by_type:
            type_desc = ", ".join(f"{k}: {v}" for k, v in sorted(by_type.items(), key=lambda x: -x[1]))
            content += f" 类型分布: {type_desc}。"

        return ReportSection(
            title="实体分析",
            content=content,
            level=2,
            data={
                "total_entities": total,
                "by_type": by_type,
                "top_entities": entity_summary.get("top_entities", [])[:10],
            },
        )

    def _build_relation_analysis(self, relation_summary: Dict) -> ReportSection:
        """关系分析"""
        total = relation_summary.get("total_relations", 0)
        by_type = relation_summary.get("by_type", {})
        cross_doc = relation_summary.get("cross_document_relations", 0)

        content = f"共发现 **{total}** 条关系。"
        if by_type:
            content += f" 类型: {', '.join(f'{k}({v})' for k, v in sorted(by_type.items(), key=lambda x: -x[1]))}。"
        if cross_doc:
            content += f" 其中 {cross_doc} 条为跨文档关系。"

        return ReportSection(
            title="关系分析",
            content=content,
            level=2,
            data=relation_summary,
        )

    def _build_kg_section(self, kg_data: Dict) -> ReportSection:
        """知识图谱"""
        stats = kg_data.get("statistics", {})
        content = (
            f"知识图谱包含 **{stats.get('total_nodes', 0)}** 个节点、"
            f"**{stats.get('total_edges', 0)}** 条边，"
            f"**{stats.get('connected_components', 0)}** 个连通分量。"
        )

        return ReportSection(
            title="知识图谱",
            content=content,
            level=2,
            data=stats,
        )

    def _build_insights_section(self, insights: List) -> ReportSection:
        """洞察发现"""
        high = [i for i in insights if i.get("importance") == "high"]
        content = f"共发现 **{len(insights)}** 条洞察"
        if high:
            content += f"，其中 **{len(high)}** 条高重要性"
            for h in high[:3]:
                content += f"\n- **{h.get('title', '')}**: {h.get('description', '')}"

        return ReportSection(
            title="洞察发现",
            content=content,
            level=2,
            data={"insights": insights},
        )

    def _build_quality_section(self, validation: Dict,
                                quality_score: Dict) -> ReportSection:
        """质量评估"""
        score = quality_score.get("overall", 0)
        errors = validation.get("errors", 0)
        warnings = validation.get("warnings", 0)

        content = f"综合质量评分 **{score:.1f}/100**。"
        if errors:
            content += f" 发现 {errors} 个错误。"
        if warnings:
            content += f" 发现 {warnings} 个警告。"
        if not errors and not warnings:
            content += " 未发现严重问题。"

        return ReportSection(
            title="质量评估",
            content=content,
            level=2,
            data={"quality_score": quality_score, "issues_summary": {
                "errors": errors, "warnings": warnings,
                "info": validation.get("info", 0),
            }},
        )

    def _build_recommendations(self, insights: List) -> ReportSection:
        """行动建议"""
        recommendations = [i for i in insights if i.get("type") == "recommendation"]
        content = f"基于分析结果，提出 **{len(recommendations)}** 条建议:"
        for rec in recommendations:
            content += f"\n- {rec.get('title', '')}: {rec.get('description', '')}"

        return ReportSection(
            title="行动建议",
            content=content,
            level=2,
            data={"recommendations": recommendations},
        )

    def _build_summary_dict(self, ingestion: Dict, entity_summary: Dict,
                            relation_summary: Dict, quality_score: Dict,
                            insights: List) -> Dict:
        """构建摘要字典"""
        return {
            "documents": ingestion.get("total_files", 0),
            "entities": entity_summary.get("total_entities", 0),
            "relations": relation_summary.get("total_relations", 0),
            "quality_score": quality_score.get("overall", 0),
            "insights": len(insights),
            "high_priority": sum(1 for i in insights if i.get("importance") == "high"),
        }
