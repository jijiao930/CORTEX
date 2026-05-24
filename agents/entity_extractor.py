"""
CORTEX Agent #5: EntityExtractor — 命名实体识别与提取

职责:
- 命名实体识别 (NER): 人名、组织、地点、日期、金额
- 自定义实体类型: 条款、百分比、产品
- 实体归一化: 金额统一为元、日期统一格式
- 实体置信度评估
- 实体去重与合并
"""

import re
import logging
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict

from .agent_base import BaseAgent

logger = logging.getLogger("cortex.agent.entity")


@dataclass
class Entity:
    """实体"""
    text: str
    entity_type: str
    confidence: float
    start_pos: int = 0
    end_pos: int = 0
    normalized_value: Optional[str] = None
    context: str = ""  # 上下文
    source_file: str = ""
    mentions: int = 1

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "type": self.entity_type,
            "confidence": round(self.confidence, 3),
            "normalized": self.normalized_value,
            "context": self.context[:100],
            "source": self.source_file,
            "mentions": self.mentions,
        }

    @property
    def unique_key(self) -> str:
        return f"{self.entity_type}:{self.normalized_value or self.text}"


class EntityExtractor(BaseAgent):
    """
    实体提取 Agent

    使用规则引擎 + 正则表达式 + 模式匹配:
    - 日期: 2024年1月1日 / 2024-01-01 / Jan 1, 2024
    - 金额: ¥100 / 100元 / 一百万元 / $100
    - 百分比: 50% / 百分之五十
    - 人名: 中文姓名 (2-4字) / 英文名
    - 组织: XX公司 / XX集团 / XX大学
    - 地点: XX省/市/区/县
    - 条款: 第X条 / 第X款
    - 电话: 手机号 / 座机号
    - 邮箱: email
    - 身份证: 18位
    """

    def __init__(self):
        super().__init__(
            name="EntityExtractor",
            description="命名实体识别·金额/日期/条款提取·实体归一化"
        )
        self._compiled_patterns = self._compile_patterns()

    def _compile_patterns(self) -> Dict[str, List[Tuple[re.Pattern, float]]]:
        """编译正则模式"""
        patterns = {
            "DATE": [
                (re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日"), 0.95),
                (re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})"), 0.95),
                (re.compile(r"(\d{4})/(\d{1,2})/(\d{1,2})"), 0.90),
                (re.compile(r"(\d{4})年(\d{1,2})月"), 0.90),
                (re.compile(r"(\d{1,2})月(\d{1,2})日"), 0.85),
            ],
            "MONEY": [
                (re.compile(r"[¥￥](\d[\d,，]*\.?\d*)\s*(万|亿)?元?"), 0.95),
                (re.compile(r"(\d[\d,，]*\.?\d*)\s*(万|亿)?元"), 0.90),
                (re.compile(r"\$(\d[\d,，]*\.?\d*)"), 0.90),
                (re.compile(r"(一|二|三|四|五|六|七|八|九|十|百|千|万|亿)+元"), 0.85),
            ],
            "PERCENTAGE": [
                (re.compile(r"(\d+\.?\d*)%"), 0.95),
                (re.compile(r"百分之(\d+\.?\d*)"), 0.90),
            ],
            "PHONE": [
                (re.compile(r"1[3-9]\d{9}"), 0.95),
                (re.compile(r"(0\d{2,3})-?(\d{7,8})"), 0.90),
            ],
            "EMAIL": [
                (re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"), 0.95),
            ],
            "ID_CARD": [
                (re.compile(r"[1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]"), 0.95),
            ],
            "LAW_ARTICLE": [
                (re.compile(r"第[一二三四五六七八九十百千\d]+条"), 0.90),
                (re.compile(r"第[一二三四五六七八九十百千\d]+款"), 0.90),
                (re.compile(r"第[一二三四五六七八九十百千\d]+项"), 0.85),
            ],
            "TERM": [
                (re.compile(r"(\d+)\s*(年|月|天|日)\s*(内|以来|期间|期限)"), 0.85),
                (re.compile(r"(自|从)\s*(\d{4}年\d{1,2}月\d{1,2}日)\s*(起|至|到)"), 0.90),
            ],
        }
        return patterns

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行实体提取"""
        documents = context_bus.get("documents", [])
        all_entities = []

        for doc_meta in documents:
            file_path = doc_meta["file_path"]
            stem = file_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]

            text = context_bus.get(f"text_{stem}", "")
            if not text:
                continue

            try:
                entities = self._extract_entities(text, file_path, config)

                # 去重合并
                merged = self._merge_entities(entities)

                all_entities.extend(merged)

                # 存储到上下文
                context_bus.set(f"entities_{stem}",
                              [e.to_dict() for e in merged],
                              source=self.name)

            except Exception as e:
                self.logger.error(f"实体提取失败: {file_path} - {e}")

        # 按类型统计
        type_stats = defaultdict(int)
        for e in all_entities:
            type_stats[e.entity_type] += 1

        summary = {
            "total_entities": len(all_entities),
            "by_type": dict(type_stats),
            "top_entities": [
                e.to_dict() for e in sorted(
                    all_entities, key=lambda x: x.confidence, reverse=True
                )[:50]
            ],
        }

        context_bus.set("all_entities", [e.to_dict() for e in all_entities],
                        source=self.name)
        context_bus.set("entity_summary", summary, source=self.name)

        return summary

    def _extract_entities(self, text: str, source_file: str,
                          config: Any) -> List[Entity]:
        """从文本中提取实体"""
        entities = []
        threshold = config.entity.confidence_threshold

        # 正则模式匹配
        for entity_type, patterns in self._compiled_patterns.items():
            for pattern, base_confidence in patterns:
                for match in pattern.finditer(text):
                    if base_confidence < threshold:
                        continue

                    matched_text = match.group(0)
                    start, end = match.start(), match.end()

                    # 上下文
                    ctx_start = max(0, start - 30)
                    ctx_end = min(len(text), end + 30)
                    context = text[ctx_start:ctx_end]

                    # 归一化
                    normalized = self._normalize_entity(
                        matched_text, entity_type, match
                    )

                    entities.append(Entity(
                        text=matched_text,
                        entity_type=entity_type,
                        confidence=base_confidence,
                        start_pos=start,
                        end_pos=end,
                        normalized_value=normalized,
                        context=context,
                        source_file=source_file,
                    ))

        # 中文人名提取（启发式）
        entities.extend(self._extract_chinese_names(text, source_file))

        # 组织名提取
        entities.extend(self._extract_organizations(text, source_file))

        # 地点提取
        entities.extend(self._extract_locations(text, source_file))

        return entities

    def _normalize_entity(self, text: str, entity_type: str,
                          match: re.Match) -> Optional[str]:
        """实体值归一化"""
        if entity_type == "MONEY":
            return self._normalize_money(text, match)
        elif entity_type == "DATE":
            return self._normalize_date(text, match)
        elif entity_type == "PERCENTAGE":
            return self._normalize_percentage(text, match)
        elif entity_type == "PHONE":
            return re.sub(r"[^\d]", "", text)
        return None

    def _normalize_money(self, text: str, match: re.Match) -> str:
        """金额归一化（统一为元）"""
        groups = match.groups()
        amount_str = groups[0] if groups else text
        amount_str = amount_str.replace(",", "").replace("，", "")

        try:
            amount = float(amount_str)
        except ValueError:
            return text

        unit = groups[1] if len(groups) > 1 and groups[1] else ""
        if unit == "万":
            amount *= 10000
        elif unit == "亿":
            amount *= 100000000

        return f"{amount:.2f}元"

    def _normalize_date(self, text: str, match: re.Match) -> str:
        """日期归一化"""
        groups = match.groups()
        if len(groups) >= 3:
            return f"{groups[0]}-{int(groups[1]):02d}-{int(groups[2]):02d}"
        elif len(groups) >= 2:
            return f"{groups[0]}-{int(groups[1]):02d}"
        return text

    def _normalize_percentage(self, text: str, match: re.Match) -> str:
        """百分比归一化"""
        groups = match.groups()
        if groups:
            return f"{groups[0]}%"
        return text

    def _extract_chinese_names(self, text: str, source_file: str) -> List[Entity]:
        """中文人名提取（启发式）"""
        entities = []
        # 常见姓氏
        surnames = set("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜"
                       "戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳丰鲍史唐"
                       "费廉岑薛雷贺倒毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄和穆萧尹")

        # 模式: "XX(姓名)说/表示/认为/提出"
        name_pattern = re.compile(r"([" + "".join(surnames) + r"][\u4e00-\u9fff]{1,3})(说|表示|认为|提出|指出|强调|要求|同意|签署)")

        for match in name_pattern.finditer(text):
            name = match.group(1)
            if 2 <= len(name) <= 4:
                entities.append(Entity(
                    text=name,
                    entity_type="PERSON",
                    confidence=0.80,
                    start_pos=match.start(),
                    end_pos=match.start() + len(name),
                    normalized_value=name,
                    source_file=source_file,
                ))

        return entities

    def _extract_organizations(self, text: str, source_file: str) -> List[Entity]:
        """组织名提取"""
        entities = []
        org_pattern = re.compile(r"[\u4e00-\u9fff]{2,10}(有限公司|股份有限公司|集团|大学|研究院|研究所|委员会|协会|基金会|银行)")

        for match in org_pattern.finditer(text):
            entities.append(Entity(
                text=match.group(0),
                entity_type="ORG",
                confidence=0.85,
                start_pos=match.start(),
                end_pos=match.end(),
                normalized_value=match.group(0),
                source_file=source_file,
            ))

        return entities

    def _extract_locations(self, text: str, source_file: str) -> List[Entity]:
        """地点提取"""
        entities = []
        loc_pattern = re.compile(r"[\u4e00-\u9fff]{2,6}(省|市|区|县|镇|村|路|街|号)")

        for match in loc_pattern.finditer(text):
            loc = match.group(0)
            if len(loc) >= 3:
                entities.append(Entity(
                    text=loc,
                    entity_type="LOCATION",
                    confidence=0.80,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    normalized_value=loc,
                    source_file=source_file,
                ))

        return entities

    def _merge_entities(self, entities: List[Entity]) -> List[Entity]:
        """去重合并实体"""
        merged: Dict[str, Entity] = {}

        for entity in entities:
            key = entity.unique_key
            if key in merged:
                existing = merged[key]
                existing.mentions += 1
                existing.confidence = max(existing.confidence, entity.confidence)
                if len(entity.context) > len(existing.context):
                    existing.context = entity.context
            else:
                merged[key] = entity

        return list(merged.values())
