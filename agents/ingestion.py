"""
CORTEX Agent #1: IngestionAgent — 文档摄入与格式检测

职责:
- 接收文档路径或批量路径
- 检测文件格式（PDF/DOCX/XLSX/图片/HTML/TXT/CSV）
- 验证文件完整性（大小、可读性、编码）
- 创建文档元数据
- 分发到后续 Agent
"""

import os
import hashlib
import mimetypes
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from .agent_base import BaseAgent, AgentResult

logger = logging.getLogger("cortex.agent.ingestion")


@dataclass
class DocumentMeta:
    """文档元数据"""
    file_path: str
    file_name: str
    file_extension: str
    mime_type: str
    file_size_bytes: int
    file_hash: str
    encoding: Optional[str] = None
    page_count: Optional[int] = None
    creation_time: Optional[float] = None
    modification_time: Optional[float] = None
    is_supported: bool = True
    requires_ocr: bool = False
    detected_language: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_extension": self.file_extension,
            "mime_type": self.mime_type,
            "file_size_bytes": self.file_size_bytes,
            "file_size_mb": round(self.file_size_bytes / (1024 * 1024), 2),
            "file_hash": self.file_hash,
            "encoding": self.encoding,
            "page_count": self.page_count,
            "is_supported": self.is_supported,
            "requires_ocr": self.requires_ocr,
            "detected_language": self.detected_language,
        }


# 格式分类
FORMAT_CATEGORIES = {
    "document": [".pdf", ".docx", ".doc", ".odt", ".rtf"],
    "spreadsheet": [".xlsx", ".xls", ".csv", ".ods"],
    "image": [".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif", ".webp"],
    "web": [".html", ".htm", ".xml"],
    "text": [".txt", ".md", ".log", ".json", ".yaml", ".yml"],
    "presentation": [".pptx", ".ppt"],
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif", ".webp"}
SCANNED_PDF_INDICATORS = ["扫描", "scan", "ocr", "image"]


class IngestionAgent(BaseAgent):
    """
    文档摄入 Agent

    作为流水线的第一步，负责:
    1. 验证文档存在且可读
    2. 检测文档格式
    3. 计算文件哈希（去重）
    4. 判断是否需要 OCR
    5. 生成文档元数据
    """

    def __init__(self):
        super().__init__(
            name="IngestionAgent",
            description="文档摄入·格式检测·批量处理·元数据生成"
        )
        self._processed_hashes: Dict[str, str] = {}  # hash -> file_path

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行文档摄入"""
        document_path = context_bus.get("document_path", "")
        batch_paths = context_bus.get("batch_paths", [])

        # 确定要处理的文件列表
        if batch_paths:
            file_paths = batch_paths
        elif document_path:
            file_paths = [document_path]
        else:
            raise ValueError("未指定文档路径")

        results = []
        errors = []

        for file_path in file_paths:
            try:
                meta = await self._ingest_single(file_path, config)
                results.append(meta.to_dict())

                # 存储到上下文
                context_bus.set(f"meta_{Path(file_path).stem}", meta.to_dict(),
                              source=self.name)

            except Exception as e:
                self.logger.error(f"摄入失败: {file_path} - {e}")
                errors.append({"file": file_path, "error": str(e)})

        # 汇总结果
        summary = {
            "total_files": len(file_paths),
            "successful": len(results),
            "failed": len(errors),
            "documents": results,
            "errors": errors,
            "requires_ocr_count": sum(1 for r in results if r.get("requires_ocr")),
            "total_size_mb": sum(r.get("file_size_mb", 0) for r in results),
        }

        # 存储文档列表到上下文
        context_bus.set("documents", results, source=self.name)
        context_bus.set("ingestion_summary", summary, source=self.name)

        self.logger.info(
            f"摄入完成: {summary['successful']}/{summary['total_files']} "
            f"文件, {summary['total_size_mb']:.1f} MB"
        )

        return summary

    async def _ingest_single(self, file_path: str, config: Any) -> DocumentMeta:
        """摄入单个文件"""
        path = Path(file_path)

        # 验证文件存在
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        if not path.is_file():
            raise ValueError(f"不是文件: {file_path}")

        # 文件大小检查
        file_size = path.stat().st_size
        max_size = config.parser.max_file_size_mb * 1024 * 1024
        if file_size > max_size:
            raise ValueError(
                f"文件过大: {file_size / (1024*1024):.1f}MB "
                f"(限制: {config.parser.max_file_size_mb}MB)"
            )

        if file_size == 0:
            raise ValueError(f"文件为空: {file_path}")

        # 计算文件哈希
        file_hash = self._compute_hash(file_path)

        # 去重检查
        if file_hash in self._processed_hashes:
            self.logger.warning(
                f"重复文件: {file_path} (与 {self._processed_hashes[file_hash]} 相同)"
            )

        self._processed_hashes[file_hash] = file_path

        # 格式检测
        ext = path.suffix.lower()
        mime_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"

        # 编码检测（文本文件）
        encoding = None
        if ext in {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".log", ".html", ".xml"}:
            encoding = self._detect_encoding(file_path)

        # 是否需要 OCR
        requires_ocr = ext in IMAGE_EXTENSIONS
        if ext == ".pdf":
            requires_ocr = await self._is_scanned_pdf(file_path)

        # 获取文件时间
        stat = path.stat()

        meta = DocumentMeta(
            file_path=str(path.absolute()),
            file_name=path.name,
            file_extension=ext,
            mime_type=mime_type,
            file_size_bytes=file_size,
            file_hash=file_hash,
            encoding=encoding,
            creation_time=stat.st_ctime,
            modification_time=stat.st_mtime,
            is_supported=ext in config.parser.supported_formats,
            requires_ocr=requires_ocr,
        )

        # PDF 页数检测
        if ext == ".pdf":
            meta.page_count = await self._get_pdf_page_count(file_path)

        return meta

    def _compute_hash(self, file_path: str, chunk_size: int = 8192) -> str:
        """计算文件 SHA256 哈希"""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(chunk_size):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]

    def _detect_encoding(self, file_path: str) -> str:
        """检测文件编码"""
        # 尝试常见编码
        encodings = ["utf-8", "gbk", "gb2312", "gb18030", "big5", "latin-1"]

        # 读取前 8KB 检测
        with open(file_path, "rb") as f:
            raw = f.read(8192)

        for enc in encodings:
            try:
                raw.decode(enc)
                return enc
            except (UnicodeDecodeError, LookupError):
                continue

        return "unknown"

    async def _is_scanned_pdf(self, file_path: str) -> bool:
        """判断 PDF 是否为扫描件"""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(file_path)
            # 检查前 3 页
            text_chars = 0
            image_count = 0
            for i, page in enumerate(doc):
                if i >= 3:
                    break
                text = page.get_text()
                text_chars += len(text.strip())
                image_count += len(page.get_images())

            doc.close()

            # 如果文字很少但有图片，可能是扫描件
            if text_chars < 50 and image_count > 0:
                return True
            return False

        except ImportError:
            # PyMuPDF 未安装，通过启发式判断
            with open(file_path, "rb") as f:
                content = f.read(4096)
            content_str = content.decode("latin-1", errors="ignore")
            return "/Image" in content_str and "/Font" not in content_str
        except Exception:
            return False

    async def _get_pdf_page_count(self, file_path: str) -> Optional[int]:
        """获取 PDF 页数"""
        try:
            import fitz
            doc = fitz.open(file_path)
            count = len(doc)
            doc.close()
            return count
        except Exception:
            return None

    def get_supported_formats(self, config: Any) -> Dict[str, List[str]]:
        """获取支持的格式分类"""
        supported = config.parser.supported_formats
        result = {}
        for category, extensions in FORMAT_CATEGORIES.items():
            matched = [ext for ext in extensions if ext in supported]
            if matched:
                result[category] = matched
        return result
