"""
CORTEX 配置管理 — 全局配置、模型参数、Agent 参数
"""

import os
import json
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


@dataclass
class ModelConfig:
    """AI 模型配置"""
    provider: str = "mimo"
    model_name: str = "mimo-v2.5-pro"
    api_key: str = ""
    api_base: str = "https://api.xiaomimimo.com/v1"
    max_tokens: int = 4096
    temperature: float = 0.3
    timeout: int = 120
    retry_count: int = 3

    @classmethod
    def from_env(cls) -> "ModelConfig":
        return cls(
            api_key=os.getenv("CORTEX_API_KEY", os.getenv("MIMO_API_KEY", "")),
            api_base=os.getenv("CORTEX_API_BASE", "https://api.xiaomimimo.com/v1"),
            model_name=os.getenv("CORTEX_MODEL", "mimo-v2.5-pro"),
        )


@dataclass
class OCRConfig:
    """OCR 引擎配置"""
    engine: str = "tesseract"  # tesseract / paddleocr / easyocr
    language: str = "chi_sim+eng"
    tesseract_cmd: str = "/usr/bin/tesseract"
    dpi: int = 300
    preprocessing: bool = True
    deskew: bool = True
    denoise: bool = True
    contrast_enhance: float = 1.5


@dataclass
class ParserConfig:
    """文档解析配置"""
    max_file_size_mb: int = 100
    supported_formats: list = field(default_factory=lambda: [
        ".pdf", ".docx", ".xlsx", ".xls", ".csv",
        ".html", ".htm", ".txt", ".md", ".json",
        ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif"
    ])
    pdf_extract_images: bool = True
    pdf_extract_tables: bool = True
    xlsx_max_rows: int = 100000
    encoding_detection: bool = True


@dataclass
class NLUConfig:
    """自然语言理解配置"""
    spacy_model: str = "zh_core_web_sm"
    max_summary_length: int = 500
    sentiment_enabled: bool = True
    classification_enabled: bool = True
    classification_categories: list = field(default_factory=lambda: [
        "合同", "发票", "报告", "简历", "法律文书",
        "财务报表", "技术文档", "学术论文", "新闻", "其他"
    ])


@dataclass
class EntityConfig:
    """实体提取配置"""
    entity_types: list = field(default_factory=lambda: [
        "PERSON", "ORG", "DATE", "MONEY", "LOCATION",
        "PRODUCT", "EVENT", "LAW", "TERM", "PERCENTAGE"
    ])
    confidence_threshold: float = 0.7
    dedup_enabled: bool = True
    normalize_money: bool = True
    normalize_date: bool = True


@dataclass
class KnowledgeGraphConfig:
    """知识图谱配置"""
    storage_backend: str = "networkx"  # networkx / neo4j
    max_entities: int = 1000000
    max_relations: int = 5000000
    entity_embedding_dim: int = 128
    similarity_threshold: float = 0.85
    auto_merge: bool = True
    export_formats: list = field(default_factory=lambda: ["json", "graphml", "gexf"])


@dataclass
class DAGConfig:
    """DAG 引擎配置"""
    max_parallel_tasks: int = 6
    task_timeout_seconds: int = 300
    retry_max: int = 3
    retry_delay_seconds: int = 5
    enable_metrics: bool = True
    log_level: str = "INFO"


@dataclass
class ServerConfig:
    """API 服务器配置"""
    host: str = "0.0.0.0"
    port: int = 8012
    workers: int = 4
    cors_origins: list = field(default_factory=lambda: ["*"])
    max_upload_size_mb: int = 200
    temp_dir: str = "/tmp/cortex"
    output_dir: str = "/data/cortex/output"


@dataclass
class CortexConfig:
    """CORTEX 全局配置"""
    model: ModelConfig = field(default_factory=ModelConfig.from_env)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    parser: ParserConfig = field(default_factory=ParserConfig)
    nlu: NLUConfig = field(default_factory=NLUConfig)
    entity: EntityConfig = field(default_factory=EntityConfig)
    knowledge_graph: KnowledgeGraphConfig = field(default_factory=KnowledgeGraphConfig)
    dag: DAGConfig = field(default_factory=DAGConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @classmethod
    def load(cls, config_path: Optional[str] = None) -> "CortexConfig":
        """从文件加载配置，不存在则使用默认值"""
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                data = json.load(f)
            config = cls()
            for section_name, section_data in data.items():
                if hasattr(config, section_name) and isinstance(section_data, dict):
                    section = getattr(config, section_name)
                    for key, value in section_data.items():
                        if hasattr(section, key):
                            setattr(section, key, value)
            return config
        return cls()

    def save(self, config_path: str):
        """保存配置到文件"""
        data = {}
        for section_name in ["model", "ocr", "parser", "nlu", "entity",
                             "knowledge_graph", "dag", "server"]:
            section = getattr(self, section_name)
            data[section_name] = {
                k: v for k, v in section.__dict__.items()
            }
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


# 全局配置单例
_config: Optional[CortexConfig] = None


def get_config() -> CortexConfig:
    global _config
    if _config is None:
        _config = CortexConfig.load(
            os.getenv("CORTEX_CONFIG", "/data/cortex/config/settings.json")
        )
    return _config


def set_config(config: CortexConfig):
    global _config
    _config = config
