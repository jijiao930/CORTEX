"""
CORTEX 提示词管理器 — 提示词工程引擎

核心功能:
- 提示词模板管理 (Jinja2 风格)
- 变量注入与验证
- 示例管理 (Few-shot)
- 版本控制
- A/B 测试支持
- Token 预估
"""

import re
import json
import time
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger("cortex.prompt")


@dataclass
class PromptTemplate:
    """提示词模板"""
    name: str
    template: str
    description: str = ""
    version: str = "1.0"
    variables: List[str] = field(default_factory=list)
    examples: List[Dict[str, str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def render(self, **kwargs) -> str:
        """渲染模板"""
        result = self.template
        for key, value in kwargs.items():
            placeholder = f"{{{{{key}}}}}"
            result = result.replace(placeholder, str(value))
        # 检查未填充的变量
        remaining = re.findall(r"\{\{(\w+)\}\}", result)
        if remaining:
            logger.warning(f"模板 '{self.name}' 有未填充的变量: {remaining}")
        return result

    def render_with_examples(self, **kwargs) -> str:
        """渲染模板 + Few-shot 示例"""
        parts = [self.render(**kwargs)]
        if self.examples:
            parts.append("\n\n## 示例\n")
            for i, example in enumerate(self.examples, 1):
                parts.append(f"### 示例 {i}")
                if "input" in example:
                    parts.append(f"输入: {example['input']}")
                if "output" in example:
                    parts.append(f"输出: {example['output']}")
                parts.append("")
        return "\n".join(parts)

    def estimate_tokens(self, **kwargs) -> int:
        """估算渲染后的 Token 数"""
        rendered = self.render(**kwargs)
        return len(rendered) // 2  # 粗略估算


class PromptManager:
    """
    提示词管理器

    管理所有 Agent 的提示词模板:
    - 注册/获取模板
    - 变量验证
    - 版本管理
    - 统计使用情况
    """

    def __init__(self):
        self._templates: Dict[str, PromptTemplate] = {}
        self._usage_stats: Dict[str, int] = {}
        self._register_built_in_templates()

    def register(self, template: PromptTemplate):
        """注册模板"""
        key = f"{template.name}:{template.version}"
        self._templates[key] = template
        # 同时注册为 latest
        self._templates[f"{template.name}:latest"] = template

    def get(self, name: str, version: str = "latest") -> Optional[PromptTemplate]:
        """获取模板"""
        key = f"{name}:{version}"
        template = self._templates.get(key)
        if template:
            self._usage_stats[name] = self._usage_stats.get(name, 0) + 1
        return template

    def render(self, name: str, version: str = "latest", **kwargs) -> str:
        """获取并渲染模板"""
        template = self.get(name, version)
        if not template:
            raise ValueError(f"模板不存在: {name}:{version}")
        return template.render_with_examples(**kwargs)

    def list_templates(self) -> List[Dict]:
        """列出所有模板"""
        seen = set()
        result = []
        for key, tmpl in self._templates.items():
            if tmpl.name not in seen:
                seen.add(tmpl.name)
                result.append({
                    "name": tmpl.name,
                    "version": tmpl.version,
                    "description": tmpl.description,
                    "variables": tmpl.variables,
                    "usage_count": self._usage_stats.get(tmpl.name, 0),
                })
        return result

    def get_stats(self) -> Dict:
        return {
            "total_templates": len(set(t.name for t in self._templates.values())),
            "total_versions": len(self._templates),
            "usage": dict(self._usage_stats),
        }

    def _register_built_in_templates(self):
        """注册内置模板"""

        # === 文档分类模板 ===
        self.register(PromptTemplate(
            name="document_classification",
            description="文档类型分类",
            variables=["document_text"],
            template="""请分析以下文档内容，判断其类型。

文档内容:
{{document_text}}

请从以下类型中选择最合适的一个:
- 合同: 具有甲方乙方、条款、签署等内容
- 发票: 具有发票号、税额、价税合计等
- 报告: 具有分析、数据、结论等内容
- 简历: 具有学历、工作经历、技能等
- 法律文书: 具有原告被告、法院、判决等
- 财务报表: 具有资产负债、利润收入等
- 技术文档: 具有API、配置、部署等
- 学术论文: 具有摘要、参考文献、实验等
- 其他: 以上都不匹配

请以JSON格式回复:
{{"category": "类型", "confidence": 0.0-1.0, "reasoning": "判断理由"}}""",
            examples=[
                {
                    "input": "甲方：北京科技有限公司，乙方：张三，合同金额100万元...",
                    "output": '{"category": "合同", "confidence": 0.95, "reasoning": "包含甲方乙方、合同金额等合同要素"}',
                },
            ],
        ))

        # === 实体提取模板 ===
        self.register(PromptTemplate(
            name="entity_extraction",
            description="命名实体识别",
            variables=["document_text"],
            template="""请从以下文档中提取所有命名实体。

文档内容:
{{document_text}}

请提取以下类型的实体:
- PERSON: 人名
- ORG: 组织/公司名
- DATE: 日期
- MONEY: 金额
- LOCATION: 地点
- PRODUCT: 产品名
- LAW: 法律法规
- PHONE: 电话号码
- EMAIL: 邮箱地址

请以JSON数组格式回复:
[
  {{"text": "实体文本", "type": "实体类型", "normalized": "归一化值", "confidence": 0.0-1.0}}
]

注意:
- 金额请归一化为元 (如 "100万元" -> "1000000.00元")
- 日期请归一化为 YYYY-MM-DD 格式
- 合并重复实体""",
        ))

        # === 关系提取模板 ===
        self.register(PromptTemplate(
            name="relation_extraction",
            description="实体关系抽取",
            variables=["document_text", "entities"],
            template="""请从以下文档中提取实体之间的关系。

文档内容:
{{document_text}}

已识别的实体:
{{entities}}

请提取实体之间的关系，关系类型包括:
- 归属: X属于Y / X隶属于Y
- 雇佣: X在Y工作 / Y雇佣X
- 签署: X签署Y
- 包含: X包含Y / X包括Y
- 因果: X导致Y / 因为X所以Y
- 时序: X在Y之前/之后
- 合作: X与Y合作
- 金额: X的金额为Y

请以JSON数组格式回复:
[
  {{"subject": "主体", "subject_type": "类型", "predicate": "关系", "object": "客体", "object_type": "类型", "confidence": 0.0-1.0, "evidence": "原文证据"}}
]""",
        ))

        # === 文档摘要模板 ===
        self.register(PromptTemplate(
            name="document_summary",
            description="文档摘要生成",
            variables=["document_text", "max_length"],
            template="""请为以下文档生成一份精炼的摘要。

文档内容:
{{document_text}}

要求:
1. 摘要长度不超过 {{max_length}} 字
2. 保留关键信息: 主体、金额、日期、核心条款
3. 使用简洁专业的语言
4. 如果是合同，突出甲方乙方、金额、期限
5. 如果是报告，突出核心发现和结论

请直接输出摘要文本，不要添加前缀。""",
        ))

        # === 知识图谱推理模板 ===
        self.register(PromptTemplate(
            name="kg_reasoning",
            description="知识图谱推理",
            variables=["entities", "relations", "question"],
            template="""基于以下知识图谱信息，回答问题。

实体:
{{entities}}

关系:
{{relations}}

问题: {{question}}

请基于图谱中的实体和关系推理回答。如果图谱中没有足够信息，请说明。
回复格式:
{{"answer": "答案", "confidence": 0.0-1.0, "reasoning": "推理过程", "sources": ["引用的实体或关系"]}}""",
        ))

        # === 洞察生成模板 ===
        self.register(PromptTemplate(
            name="insight_generation",
            description="洞察生成",
            variables=["entity_stats", "relation_stats", "doc_stats"],
            template="""基于以下文档分析数据，生成有价值的洞察。

实体统计:
{{entity_stats}}

关系统计:
{{relation_stats}}

文档统计:
{{doc_stats}}

请从以下维度生成洞察:
1. 模式发现: 实体分布是否有明显模式？
2. 异常检测: 是否有异常值或不一致？
3. 关联分析: 实体间是否存在值得关注的关联？
4. 趋势识别: 是否能识别出趋势？
5. 行动建议: 基于分析结果，有什么建议？

请以JSON数组格式回复:
[
  {{"type": "pattern/anomaly/trend/summary/recommendation", "title": "标题", "description": "描述", "importance": "high/medium/low", "confidence": 0.0-1.0}}
]""",
        ))

        # === 问答模板 ===
        self.register(PromptTemplate(
            name="qa_system",
            description="知识问答",
            variables=["context", "question"],
            template="""你是一个文档智能分析助手。请基于以下上下文信息回答问题。

上下文信息:
{{context}}

问题: {{question}}

要求:
1. 只基于上下文中的信息回答
2. 如果上下文没有相关信息，请明确说明
3. 引用具体的实体、关系或数据作为证据
4. 回答要准确、简洁

请以JSON格式回复:
{{"answer": "答案", "confidence": 0.0-1.0, "evidence": ["引用的证据"], "entities": ["涉及的实体"]}}""",
        ))

        # === 验证模板 ===
        self.register(PromptTemplate(
            name="validation",
            description="结果验证",
            variables=["entities", "relations", "document_text"],
            template="""请验证以下提取结果的准确性。

提取的实体:
{{entities}}

提取的关系:
{{relations}}

原文:
{{document_text}}

请检查:
1. 实体是否正确识别？是否有遗漏？
2. 关系是否正确？是否有逻辑矛盾？
3. 归一化值是否正确？
4. 置信度是否合理？

请以JSON格式回复:
{{
  "entity_issues": [{{"entity": "实体", "issue": "问题", "severity": "error/warning/info"}}],
  "relation_issues": [{{"relation": "关系", "issue": "问题", "severity": "error/warning/info"}}],
  "missing_entities": ["遗漏的实体"],
  "overall_quality": 0-100,
  "suggestions": ["改进建议"]
}}""",
        ))
