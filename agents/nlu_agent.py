"""
CORTEX Agent #4: NLUnderstandingAgent — 自然语言理解 (LLM 增强版)

双引擎策略:
1. LLM 引擎: 使用大模型进行深度语义理解
2. 规则引擎: LLM 不可用时的降级方案

职责:
- 文档分类 (LLM 分类 + 规则兜底)
- 抽象式摘要 (LLM 生成 + 抽取式兜底)
- 情感分析 (LLM 判断 + 词典兜底)
- 关键词提取 (LLM + TF-IDF)
- 可读性评估 (规则)
"""

import re
import json
import time
import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .agent_base import BaseAgent, LLMNotAvailable

logger = logging.getLogger("cortex.agent.nlu")


@dataclass
class NLUResult:
    """NLU 分析结果"""
    source_file: str
    summary: str
    category: str
    category_confidence: float
    sentiment: Dict[str, float]
    keywords: List[Tuple[str, float]]
    language: str
    readability_score: float
    statistics: Dict[str, Any]
    key_entities_mentioned: List[str]
    main_topics: List[str]
    llm_enhanced: bool = False

    def to_dict(self) -> dict:
        return {
            "source_file": self.source_file,
            "summary": self.summary,
            "category": self.category,
            "category_confidence": round(self.category_confidence, 3),
            "sentiment": self.sentiment,
            "keywords": self.keywords[:20],
            "language": self.language,
            "readability_score": round(self.readability_score, 2),
            "statistics": self.statistics,
            "key_entities_mentioned": self.key_entities_mentioned[:10],
            "main_topics": self.main_topics[:5],
            "llm_enhanced": self.llm_enhanced,
        }


class NLUnderstandingAgent(BaseAgent):
    """
    自然语言理解 Agent (LLM 增强版)

    核心逻辑:
    1. 尝试 LLM 调用进行深度分析
    2. LLM 失败时降级到规则引擎
    3. 两种引擎的结果可对比验证
    """

    def __init__(self):
        super().__init__(
            name="NLUnderstandingAgent",
            description="语义理解·摘要·情感·分类·关键词提取"
        )
        self._category_keywords = {
            "合同": ["甲方", "乙方", "合同", "签署", "条款", "违约", "赔偿", "生效", "终止"],
            "发票": ["发票", "税额", "价税", "开票", "纳税人", "增值税", "发票号"],
            "报告": ["报告", "分析", "数据", "统计", "趋势", "结论", "建议"],
            "简历": ["简历", "学历", "工作经历", "技能", "应聘", "毕业"],
            "法律文书": ["原告", "被告", "法院", "判决", "诉讼", "律师", "法律"],
            "财务报表": ["资产", "负债", "利润", "收入", "支出", "财务", "报表"],
            "技术文档": ["API", "接口", "配置", "部署", "架构", "版本", "技术"],
            "学术论文": ["摘要", "关键词", "参考文献", "实验", "方法论", "结论"],
        }
        self._positive_words = {
            "好", "优秀", "成功", "增长", "提升", "突破", "创新", "卓越",
            "满意", "推荐", "支持", "完善", "稳定", "高效", "显著",
        }
        self._negative_words = {
            "差", "失败", "下降", "损失", "问题", "风险", "缺陷", "不足",
            "投诉", "违规", "故障", "延迟", "困难", "下降", "恶化",
        }

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行 NLU 分析"""
        documents = context_bus.get("documents", [])
        nlu_results = []

        for doc_meta in documents:
            file_path = doc_meta["file_path"]
            stem = file_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]

            text = context_bus.get(f"text_{stem}", "")
            if not text:
                ocr_results = context_bus.get("ocr_results", [])
                for ocr in ocr_results:
                    if ocr.get("source_file") == file_path:
                        text = ocr.get("full_text", "")
                        break

            if not text or len(text.strip()) < 10:
                self.logger.warning(f"文本过短，跳过 NLU: {file_path}")
                continue

            try:
                result = await self._analyze_document(text, file_path, config)
                nlu_results.append(result.to_dict())

                context_bus.set(f"nlu_{stem}", result.to_dict(), source=self.name)
                context_bus.set(f"summary_{stem}", result.summary, source=self.name)
                context_bus.set(f"category_{stem}", result.category, source=self.name)

            except Exception as e:
                self.logger.error(f"NLU 分析失败: {file_path} - {e}")
                nlu_results.append({"source_file": file_path, "error": str(e)})

        summary = {
            "total_analyzed": len(nlu_results),
            "categories": Counter(r.get("category", "未知") for r in nlu_results),
            "avg_sentiment": self._avg_sentiment(nlu_results),
            "llm_enhanced_count": sum(1 for r in nlu_results if r.get("llm_enhanced")),
            "results": nlu_results,
        }

        context_bus.set("nlu_results", nlu_results, source=self.name)
        return summary

    async def _analyze_document(self, text: str, file_path: str,
                                 config: Any) -> NLUResult:
        """分析单个文档 (双引擎)"""
        stats = self._compute_statistics(text)
        language = self._detect_language(text)
        readability = self._compute_readability(text, stats)

        # 尝试 LLM 引擎
        llm_enhanced = False
        llm_summary = ""
        llm_category = ""
        llm_category_conf = 0.0
        llm_sentiment = {}
        llm_keywords = []
        llm_entities = []
        llm_topics = []

        try:
            llm_result = await self._llm_analyze(text[:3000])  # 截断避免超 Token
            llm_summary = llm_result.get("summary", "")
            llm_category = llm_result.get("category", "")
            llm_category_conf = llm_result.get("confidence", 0.0)
            llm_sentiment = llm_result.get("sentiment", {})
            llm_keywords = llm_result.get("keywords", [])
            llm_entities = llm_result.get("key_entities", [])
            llm_topics = llm_result.get("topics", [])
            llm_enhanced = True
            self.logger.info(f"LLM 分析成功: {file_path}")
        except (LLMNotAvailable, Exception) as e:
            self.logger.info(f"LLM 分析不可用，使用规则引擎: {e}")

        # 规则引擎兜底
        rule_summary = self._extract_summary(text, config.nlu.max_summary_length)
        rule_category = self._classify_document(text, config.nlu.classification_categories)
        rule_sentiment = self._analyze_sentiment(text)
        rule_keywords = self._extract_keywords(text, top_n=20)

        # 合并结果 (LLM 优先，规则补充)
        return NLUResult(
            source_file=file_path,
            summary=llm_summary or rule_summary,
            category=llm_category or rule_category,
            category_confidence=llm_category_conf if llm_category else 0.75,
            sentiment=llm_sentiment if llm_sentiment else rule_sentiment,
            keywords=llm_keywords if llm_keywords else rule_keywords,
            language=language,
            readability_score=readability,
            statistics=stats,
            key_entities_mentioned=llm_entities,
            main_topics=llm_topics,
            llm_enhanced=llm_enhanced,
        )

    async def _llm_analyze(self, text: str) -> Dict:
        """LLM 深度分析"""
        prompt = self.render_prompt("document_classification", document_text=text)
        messages = [
            {"role": "system", "content": "你是一个专业的文档分析AI。请严格按照JSON格式回复。"},
            {"role": "user", "content": prompt},
        ]

        # 先做分类
        classification = await self.llm_chat_json(messages)

        # 再做摘要
        summary_prompt = self.render_prompt(
            "document_summary",
            document_text=text[:2000],
            max_length=200,
        )
        summary_messages = [
            {"role": "system", "content": "你是一个专业的文档摘要AI。"},
            {"role": "user", "content": summary_prompt},
        ]
        summary_text = await self.llm_chat(summary_messages)

        # 合并结果
        return {
            "summary": summary_text.strip(),
            "category": classification.get("category", "其他"),
            "confidence": classification.get("confidence", 0.7),
            "sentiment": classification.get("sentiment", {"label": "中性", "positive": 0.33, "negative": 0.33, "neutral": 0.34}),
            "keywords": [(kw, 1.0) for kw in classification.get("keywords", [])],
            "key_entities": classification.get("key_entities", []),
            "topics": classification.get("topics", []),
        }

    # === 规则引擎 (降级方案) ===

    def _compute_statistics(self, text: str) -> Dict[str, Any]:
        chars = len(text)
        chinese_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        sentences = max(1, len(re.split(r"[。！？.!?]+", text)) - 1)
        words = chinese_chars + len(re.findall(r"[a-zA-Z]+", text))
        paragraphs = max(1, len([p for p in text.split("\n\n") if p.strip()]))
        return {
            "total_chars": chars, "chinese_chars": chinese_chars,
            "english_chars": chars - chinese_chars, "sentences": sentences,
            "words": words, "paragraphs": paragraphs,
            "avg_sentence_length": round(words / max(sentences, 1), 1),
            "avg_paragraph_length": round(sentences / max(paragraphs, 1), 1),
        }

    def _extract_summary(self, text: str, max_length: int) -> str:
        sentences = re.split(r"[。！？.!?]+", text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        if not sentences:
            return text[:max_length]
        word_freq = Counter()
        for sent in sentences:
            word_freq.update(list(sent))
        scored = []
        for i, sent in enumerate(sentences):
            score = sum(word_freq.get(c, 0) for c in sent)
            position_weight = 1.0 / (1 + i * 0.1)
            scored.append((score * position_weight, i, sent))
        scored.sort(reverse=True)
        selected = sorted(scored[:5], key=lambda x: x[1])
        summary = "。".join(s[2] for s in selected)
        return summary[:max_length] + ("..." if len(summary) > max_length else "")

    def _classify_document(self, text: str, categories: List[str]) -> str:
        scores = {}
        text_lower = text.lower()
        for category, keywords in self._category_keywords.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[category] = score
        return max(scores, key=scores.get) if scores else "其他"

    def _analyze_sentiment(self, text: str) -> Dict[str, float]:
        chars = set(text)
        positive = len(chars & self._positive_words)
        negative = len(chars & self._negative_words)
        total = positive + negative
        if total == 0:
            return {"positive": 0.33, "negative": 0.33, "neutral": 0.34, "label": "中性"}
        pos_ratio = positive / total
        neg_ratio = negative / total
        neutral = max(0, 1 - pos_ratio - neg_ratio)
        label = "正面" if pos_ratio > neg_ratio + 0.1 else "负面" if neg_ratio > pos_ratio + 0.1 else "中性"
        return {"positive": round(pos_ratio, 3), "negative": round(neg_ratio, 3),
                "neutral": round(neutral, 3), "label": label}

    def _extract_keywords(self, text: str, top_n: int = 20) -> List[Tuple[str, float]]:
        chinese_words = re.findall(r"[\u4e00-\u9fff]{2,4}", text)
        english_words = re.findall(r"[a-zA-Z]{3,}", text)
        all_words = chinese_words + [w.lower() for w in english_words]
        word_counts = Counter(all_words)
        total = sum(word_counts.values())
        return sorted(
            [(w, c / total) for w, c in word_counts.items()],
            key=lambda x: x[1], reverse=True
        )[:top_n]

    def _detect_language(self, text: str) -> str:
        chinese = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        english = len(re.findall(r"[a-zA-Z]", text))
        total = chinese + english
        if total == 0:
            return "unknown"
        cn_ratio = chinese / total
        return "zh-CN" if cn_ratio > 0.5 else "zh-CN/en" if cn_ratio > 0.2 else "en"

    def _compute_readability(self, text: str, stats: Dict) -> float:
        avg_sent_len = stats["avg_sentence_length"]
        avg_word_len = stats["total_chars"] / max(stats["words"], 1)
        score = 100 - (avg_sent_len * 0.5 + avg_word_len * 2)
        return max(0, min(100, score))

    def _avg_sentiment(self, results: List[Dict]) -> Dict:
        sentiments = [r.get("sentiment", {}) for r in results if "sentiment" in r]
        if not sentiments:
            return {"positive": 0, "negative": 0, "neutral": 0}
        return {
            "positive": round(sum(s.get("positive", 0) for s in sentiments) / len(sentiments), 3),
            "negative": round(sum(s.get("negative", 0) for s in sentiments) / len(sentiments), 3),
            "neutral": round(sum(s.get("neutral", 0) for s in sentiments) / len(sentiments), 3),
        }
