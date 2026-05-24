"""
CORTEX Agent 测试

测试各 Agent 的核心逻辑
"""

import asyncio
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.context_bus import ContextBus
from core.config import CortexConfig


class MockConfig:
    """模拟配置"""
    def __init__(self):
        self.ocr = type("OCR", (), {
            "engine": "tesseract", "language": "chi_sim+eng",
            "dpi": 300, "preprocessing": True, "deskew": True,
            "denoise": True, "contrast_enhance": 1.5,
        })()
        self.parser = type("Parser", (), {
            "max_file_size_mb": 100,
            "supported_formats": [".pdf", ".docx", ".xlsx", ".csv", ".html", ".txt", ".md", ".json"],
            "pdf_extract_images": True, "pdf_extract_tables": True,
            "xlsx_max_rows": 100000, "encoding_detection": True,
        })()
        self.nlu = type("NLU", (), {
            "spacy_model": "zh_core_web_sm",
            "max_summary_length": 500,
            "sentiment_enabled": True,
            "classification_enabled": True,
            "classification_categories": ["合同", "发票", "报告", "简历"],
        })()
        self.entity = type("Entity", (), {
            "entity_types": ["PERSON", "ORG", "DATE", "MONEY"],
            "confidence_threshold": 0.7,
            "dedup_enabled": True,
            "normalize_money": True,
            "normalize_date": True,
        })()
        self.knowledge_graph = type("KG", (), {
            "storage_backend": "networkx",
            "max_entities": 1000000,
            "similarity_threshold": 0.85,
            "auto_merge": True,
        })()
        self.xlsx_max_rows = 100000


# === NLU Agent Tests ===

class TestNLUnderstandingAgent:
    """NLU Agent 测试"""

    @pytest.mark.asyncio
    async def test_analyze_text(self):
        """文本分析"""
        from agents.nlu_agent import NLUnderstandingAgent
        agent = NLUnderstandingAgent()

        text = "甲方：北京科技有限公司。乙方：张三。合同金额：100万元。签署日期：2024年6月1日。"
        result = agent._analyze_text(text, "test.pdf", MockConfig())

        assert result.category == "合同"
        assert result.total_chars > 0
        assert len(result.keywords) > 0
        assert result.language in ("zh-CN", "zh-CN/en")

    def test_classify_document(self):
        """文档分类"""
        from agents.nlu_agent import NLUnderstandingAgent
        agent = NLUnderstandingAgent()

        config = MockConfig()
        assert agent._classify_document("甲方乙方合同签署", config.nlu.classification_categories) == "合同"
        assert agent._classify_document("发票号码税额增值税", config.nlu.classification_categories) == "发票"

    def test_sentiment_analysis(self):
        """情感分析"""
        from agents.nlu_agent import NLUnderstandingAgent
        agent = NLUnderstandingAgent()

        result = agent._analyze_sentiment("这个项目非常成功，取得了优秀的成果。")
        assert result["label"] == "正面"

        result = agent._analyze_sentiment("项目失败了，存在很多问题和风险。")
        assert result["label"] == "负面"

    def test_extract_keywords(self):
        """关键词提取"""
        from agents.nlu_agent import NLUnderstandingAgent
        agent = NLUnderstandingAgent()

        keywords = agent._extract_keywords("人工智能技术在医疗领域的应用前景广阔", top_n=5)
        assert len(keywords) > 0

    def test_detect_language(self):
        """语言检测"""
        from agents.nlu_agent import NLUnderstandingAgent
        agent = NLUnderstandingAgent()

        assert agent._detect_language("这是一段中文文本") == "zh-CN"
        assert agent._detect_language("This is English text") == "en"

    def test_compute_statistics(self):
        """统计计算"""
        from agents.nlu_agent import NLUnderstandingAgent
        agent = NLUnderstandingAgent()

        stats = agent._compute_statistics("这是一段测试文本。包含多个句子！还有感叹号？")
        assert stats["total_chars"] > 0
        assert stats["chinese_chars"] > 0
        assert stats["sentences"] >= 3

    def test_compute_readability(self):
        """可读性评估"""
        from agents.nlu_agent import NLUnderstandingAgent
        agent = NLUnderstandingAgent()

        stats = {"avg_sentence_length": 10, "total_chars": 100, "words": 30}
        score = agent._compute_readability("测试文本", stats)
        assert 0 <= score <= 100


# === Entity Extractor Tests ===

class TestEntityExtractor:
    """实体提取测试"""

    def test_compile_patterns(self):
        """模式编译"""
        from agents.entity_extractor import EntityExtractor
        agent = EntityExtractor()
        assert "DATE" in agent._compiled_patterns
        assert "MONEY" in agent._compiled_patterns

    def test_normalize_money(self):
        """金额归一化"""
        from agents.entity_extractor import EntityExtractor
        import re
        agent = EntityExtractor()

        match = re.search(r"(\d+\.?\d*)\s*(万|亿)?", "100万元")
        assert match
        result = agent._normalize_money("100万元", match)
        assert "1000000" in result

    def test_normalize_date(self):
        """日期归一化"""
        from agents.entity_extractor import EntityExtractor
        import re
        agent = EntityExtractor()

        match = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", "2024年6月1日")
        assert match
        result = agent._normalize_date("2024年6月1日", match)
        assert result == "2024-06-01"

    def test_extract_entities_regex(self):
        """正则实体提取"""
        from agents.entity_extractor import EntityExtractor
        agent = EntityExtractor()
        config = MockConfig()

        text = "合同金额为100万元，签署日期2024年6月1日，联系人张三，电话13800138000"
        entities = agent._extract_entities(text, "test.pdf", config)

        types = {e.entity_type for e in entities}
        assert "MONEY" in types or any("MONEY" in e.entity_type for e in entities)

    def test_merge_entities(self):
        """实体合并"""
        from agents.entity_extractor import EntityExtractor, Entity
        agent = EntityExtractor()

        entities = [
            Entity(text="张三", entity_type="PERSON", confidence=0.8),
            Entity(text="张三", entity_type="PERSON", confidence=0.9),
            Entity(text="李四", entity_type="PERSON", confidence=0.7),
        ]
        merged = agent._merge_entities(entities)
        assert len(merged) == 2

    def test_extract_chinese_names(self):
        """中文人名提取"""
        from agents.entity_extractor import EntityExtractor
        agent = EntityExtractor()

        names = agent._extract_chinese_names("张三表示这个方案可行", "test.txt")
        assert len(names) > 0

    def test_extract_organizations(self):
        """组织名提取"""
        from agents.entity_extractor import EntityExtractor
        agent = EntityExtractor()

        orgs = agent._extract_organizations("阿里巴巴有限公司和腾讯科技公司合作", "test.txt")
        assert len(orgs) >= 1


# === Relation Extractor Tests ===

class TestRelationExtractor:
    """关系提取测试"""

    def test_compile_patterns(self):
        """关系模式编译"""
        from agents.relation_extractor import RelationExtractor
        agent = RelationExtractor()
        assert "归属" in agent._compiled_patterns
        assert "签署" in agent._compiled_patterns

    def test_extract_pattern_relations(self):
        """模式关系抽取"""
        from agents.relation_extractor import RelationExtractor
        agent = RelationExtractor()

        text = "张三在北京科技有限公司工作"
        entity_index = {"张三": [{"type": "PERSON"}], "北京科技有限公司": [{"type": "ORG"}]}
        relations = agent._extract_pattern_relations(text, entity_index, "test.txt")
        assert len(relations) > 0

    def test_infer_relation_type(self):
        """关系类型推断"""
        from agents.relation_extractor import RelationExtractor
        agent = RelationExtractor()

        assert agent._infer_relation_type("PERSON", "ORG") == "隶属于"
        assert agent._infer_relation_type("ORG", "LOCATION") == "位于"


# === Knowledge Graph Tests ===

class TestKnowledgeGraph:
    """知识图谱测试"""

    def test_add_node(self):
        """添加节点"""
        from agents.knowledge_graph import KnowledgeGraph, KGNode
        kg = KnowledgeGraph()
        node = KGNode(node_id="n1", label="测试", node_type="TEST")
        kg.add_node(node)
        assert len(kg.nodes) == 1

    def test_merge_node(self):
        """节点合并"""
        from agents.knowledge_graph import KnowledgeGraph, KGNode
        kg = KnowledgeGraph()
        kg.add_node(KGNode(node_id="n1", label="测试", node_type="TEST", mention_count=1))
        kg.add_node(KGNode(node_id="n1", label="测试", node_type="TEST", mention_count=1))
        assert kg.nodes["n1"].mention_count == 2

    def test_add_edge(self):
        """添加边"""
        from agents.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
        kg = KnowledgeGraph()
        kg.add_node(KGNode(node_id="n1", label="A", node_type="T"))
        kg.add_node(KGNode(node_id="n2", label="B", node_type="T"))
        edge = KGEdge(source_id="n1", target_id="n2", relation_type="关联")
        assert kg.add_edge(edge)
        assert len(kg.edges) == 1

    def test_get_neighbors(self):
        """邻居查询"""
        from agents.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
        kg = KnowledgeGraph()
        kg.add_node(KGNode(node_id="n1", label="A", node_type="T"))
        kg.add_node(KGNode(node_id="n2", label="B", node_type="T"))
        kg.add_edge(KGEdge(source_id="n1", target_id="n2", relation_type="关联"))

        neighbors = kg.get_neighbors("n1")
        assert len(neighbors) == 1
        assert neighbors[0].label == "B"

    def test_find_path(self):
        """路径查找"""
        from agents.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
        kg = KnowledgeGraph()
        for i in range(4):
            kg.add_node(KGNode(node_id=f"n{i}", label=f"Node{i}", node_type="T"))
        kg.add_edge(KGEdge(source_id="n0", target_id="n1", relation_type="R"))
        kg.add_edge(KGEdge(source_id="n1", target_id="n2", relation_type="R"))
        kg.add_edge(KGEdge(source_id="n2", target_id="n3", relation_type="R"))

        path = kg.find_path("n0", "n3")
        assert path is not None
        assert len(path) == 4

    def test_statistics(self):
        """统计"""
        from agents.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
        kg = KnowledgeGraph()
        kg.add_node(KGNode(node_id="n1", label="A", node_type="PERSON"))
        kg.add_node(KGNode(node_id="n2", label="B", node_type="ORG"))
        kg.add_edge(KGEdge(source_id="n1", target_id="n2", relation_type="隶属"))

        stats = kg.get_statistics()
        assert stats["total_nodes"] == 2
        assert stats["total_edges"] == 1
        assert "PERSON" in stats["node_types"]


# === Validator Tests ===

class TestValidator:
    """验证器测试"""

    def test_validate_entities(self):
        """实体验证"""
        from agents.validator import ValidatorAgent
        agent = ValidatorAgent()

        entities = [
            {"text": "张三", "type": "PERSON", "confidence": 0.9},
            {"text": "", "type": "PERSON", "confidence": 0.5},
        ]
        issues = agent._validate_entities(entities)
        assert any(i.severity == "error" for i in issues)

    def test_quality_score(self):
        """质量评分"""
        from agents.validator import ValidatorAgent, QualityScore
        agent = ValidatorAgent()

        entities = [{"confidence": 0.9} for _ in range(10)]
        relations = [{"confidence": 0.8} for _ in range(5)]
        score = agent._compute_quality_score(entities, relations, [])
        assert 0 < score.overall <= 100


# === Report Generator Tests ===

class TestReportGenerator:
    """报告生成测试"""

    def test_build_executive_summary(self):
        """执行摘要"""
        from agents.report_generator import ReportGenerator
        agent = ReportGenerator()

        section = agent._build_executive_summary(
            {"total_files": 5, "total_size_mb": 10.5},
            {"total_entities": 100, "by_type": {"PERSON": 30, "ORG": 70}},
            {"total_relations": 50},
            [{"importance": "high"}, {"importance": "low"}],
            {"overall": 85.5}
        )
        assert "5" in section.content
        assert "100" in section.content


# === Insight Generator Tests ===

class TestInsightGenerator:
    """洞察生成测试"""

    def test_entity_distribution_insights(self):
        """实体分布洞察"""
        from agents.insight_generator import InsightGenerator
        agent = InsightGenerator()

        entities = [{"text": "张三", "type": "PERSON"} for _ in range(10)]
        summary = {"by_type": {"PERSON": 10}, "total_entities": 10}

        insights = agent._entity_distribution_insights(entities, summary)
        assert len(insights) > 0

    def test_numerical_insights(self):
        """数值洞察"""
        from agents.insight_generator import InsightGenerator
        agent = InsightGenerator()

        entities = [
            {"type": "MONEY", "normalized": "1000000.00元"},
            {"type": "MONEY", "normalized": "500000.00元"},
        ]
        insights = agent._numerical_insights(entities)
        assert len(insights) > 0


# === Q&A Agent Tests ===

class TestQAAgent:
    """问答 Agent 测试"""

    def test_classify_question(self):
        """问题分类"""
        from agents.qa_agent import QAAgent
        agent = QAAgent()

        assert agent._classify_question("张三是谁？") == "entity_lookup"
        assert agent._classify_question("张三和李四什么关系？") == "relation_query"
        assert agent._classify_question("总共多少金额？") == "aggregation"

    def test_extract_mentioned_entities(self):
        """从问题提取实体"""
        from agents.qa_agent import QAAgent
        agent = QAAgent()

        entities = [{"text": "张三", "type": "PERSON"}, {"text": "北京", "type": "LOCATION"}]
        mentioned = agent._extract_mentioned_entities("张三在哪里？", entities)
        assert len(mentioned) == 1
        assert mentioned[0]["text"] == "张三"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
