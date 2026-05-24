"""
CORTEX Agent #2: OCRAgent — 光学字符识别与文本提取

职责:
- 图像预处理（去噪、倾斜校正、对比度增强）
- OCR 文字提取（Tesseract / PaddleOCR）
- 表格区域检测与结构化识别
- 多语言支持（中英文为主）
- 置信度评估
"""

import os
import io
import logging
import time
import re
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .agent_base import BaseAgent, AgentResult

logger = logging.getLogger("cortex.agent.ocr")


@dataclass
class OCRBlock:
    """OCR 识别块"""
    text: str
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h
    block_type: str = "text"  # text / table / header / footer
    language: Optional[str] = None
    line_count: int = 1

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "bbox": self.bbox,
            "block_type": self.block_type,
            "language": self.language,
            "line_count": self.line_count,
        }


@dataclass
class OCRResult:
    """OCR 处理结果"""
    source_file: str
    full_text: str
    blocks: List[OCRBlock]
    total_chars: int
    avg_confidence: float
    processing_time_ms: float
    pages_processed: int
    tables_detected: int
    language_distribution: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source_file": self.source_file,
            "full_text_length": len(self.full_text),
            "total_chars": self.total_chars,
            "avg_confidence": round(self.avg_confidence, 3),
            "blocks_count": len(self.blocks),
            "pages_processed": self.pages_processed,
            "tables_detected": self.tables_detected,
            "processing_time_ms": round(self.processing_time_ms, 1),
            "language_distribution": self.language_distribution,
        }


class OCRAgent(BaseAgent):
    """
    OCR Agent — 光学字符识别

    支持:
    - 图像文件直接 OCR
    - PDF 扫描件逐页 OCR
    - 图像预处理流水线
    - 表格区域检测
    - 中英文混合识别
    """

    def __init__(self):
        super().__init__(
            name="OCRAgent",
            description="图像预处理·OCR文字提取·表格识别·多语言支持"
        )
        self._tesseract_available: Optional[bool] = None
        self._paddle_available: Optional[bool] = None

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行 OCR 处理"""
        documents = context_bus.get("documents", [])
        if not documents:
            return {"status": "no_documents", "results": []}

        ocr_results = []

        for doc_meta in documents:
            if not doc_meta.get("requires_ocr", False):
                continue

            file_path = doc_meta["file_path"]
            ext = doc_meta.get("file_extension", "")

            try:
                if ext == ".pdf":
                    result = await self._ocr_pdf(file_path, config)
                elif ext in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif", ".webp"}:
                    result = await self._ocr_image(file_path, config)
                else:
                    self.logger.info(f"跳过非 OCR 文件: {file_path}")
                    continue

                ocr_results.append(result.to_dict())

                # 存储 OCR 文本到上下文
                context_bus.set(
                    f"ocr_text_{os.path.basename(file_path)}",
                    result.full_text,
                    source=self.name
                )

            except Exception as e:
                self.logger.error(f"OCR 处理失败: {file_path} - {e}")
                ocr_results.append({
                    "source_file": file_path,
                    "error": str(e),
                    "success": False,
                })

        # 汇总
        summary = {
            "total_ocr_files": len(ocr_results),
            "successful": sum(1 for r in ocr_results if "error" not in r),
            "total_chars_extracted": sum(
                r.get("total_chars", 0) for r in ocr_results
            ),
            "results": ocr_results,
        }

        context_bus.set("ocr_results", ocr_results, source=self.name)
        context_bus.set("ocr_summary", summary, source=self.name)

        return summary

    async def _ocr_pdf(self, pdf_path: str, config: Any) -> OCRResult:
        """PDF 扫描件 OCR"""
        start_time = time.time()
        all_blocks = []
        full_text_parts = []
        pages_processed = 0

        try:
            import fitz  # PyMuPDF
            doc = fitz.open(pdf_path)

            for page_idx in range(len(doc)):
                page = doc[page_idx]
                pix = page.get_pixmap(dpi=config.ocr.dpi)
                img_bytes = pix.tesseractpng

                # 预处理
                processed = self._preprocess_image(img_bytes, config)

                # OCR
                blocks = self._run_tesseract(processed, config.ocr.language)
                all_blocks.extend(blocks)
                full_text_parts.append(
                    "\n".join(b.text for b in blocks)
                )
                pages_processed += 1

            doc.close()

        except ImportError:
            # PyMuPDF 不可用，尝试直接 OCR
            self.logger.warning("PyMuPDF 不可用，尝试备用方案")
            blocks = self._run_tesseract_on_file(pdf_path, config.ocr.language)
            all_blocks.extend(blocks)
            full_text_parts.append("\n".join(b.text for b in blocks))
            pages_processed = 1

        full_text = "\n\n".join(full_text_parts)
        avg_conf = (
            sum(b.confidence for b in all_blocks) / len(all_blocks)
            if all_blocks else 0
        )

        return OCRResult(
            source_file=pdf_path,
            full_text=full_text,
            blocks=all_blocks,
            total_chars=len(full_text),
            avg_confidence=avg_conf,
            processing_time_ms=(time.time() - start_time) * 1000,
            pages_processed=pages_processed,
            tables_detected=sum(1 for b in all_blocks if b.block_type == "table"),
        )

    async def _ocr_image(self, image_path: str, config: Any) -> OCRResult:
        """单张图片 OCR"""
        start_time = time.time()

        with open(image_path, "rb") as f:
            img_bytes = f.read()

        # 预处理
        processed = self._preprocess_image(img_bytes, config)

        # OCR
        blocks = self._run_tesseract(processed, config.ocr.language)
        full_text = "\n".join(b.text for b in blocks)

        avg_conf = (
            sum(b.confidence for b in blocks) / len(blocks)
            if blocks else 0
        )

        return OCRResult(
            source_file=image_path,
            full_text=full_text,
            blocks=blocks,
            total_chars=len(full_text),
            avg_confidence=avg_conf,
            processing_time_ms=(time.time() - start_time) * 1000,
            pages_processed=1,
            tables_detected=sum(1 for b in blocks if b.block_type == "table"),
        )

    def _preprocess_image(self, img_bytes: bytes, config: Any) -> bytes:
        """图像预处理流水线"""
        try:
            from PIL import Image, ImageEnhance, ImageFilter
            import io

            img = Image.open(io.BytesIO(img_bytes))

            # 转灰度
            if img.mode != "L":
                img = img.convert("L")

            # 对比度增强
            if config.ocr.contrast_enhance != 1.0:
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(config.ocr.contrast_enhance)

            # 去噪
            if config.ocr.denoise:
                img = img.filter(ImageFilter.MedianFilter(size=3))

            # 倾斜校正（简化版）
            if config.ocr.deskew:
                img = self._deskew_image(img)

            # 转回字节
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        except ImportError:
            self.logger.warning("Pillow 不可用，跳过预处理")
            return img_bytes

    def _deskew_image(self, img: Any) -> Any:
        """倾斜校正（简化版）"""
        # 使用投影法估计倾斜角度
        try:
            import numpy as np
            arr = np.array(img)

            # 二值化
            binary = (arr < 128).astype(np.uint8)

            # 尝试小角度范围
            best_angle = 0
            best_score = 0

            for angle in range(-5, 6):
                # 简化的投影分析
                rotated = np.rot90(binary, k=angle // 90) if abs(angle) >= 90 else binary
                projection = np.sum(rotated, axis=1)
                score = np.max(projection) - np.min(projection)
                if score > best_score:
                    best_score = score
                    best_angle = angle

            if abs(best_angle) > 0.5:
                img = img.rotate(-best_angle, fillcolor=255, expand=True)

        except ImportError:
            pass

        return img

    def _run_tesseract(self, img_bytes: bytes, language: str) -> List[OCRBlock]:
        """运行 Tesseract OCR"""
        blocks = []

        try:
            import pytesseract
            from PIL import Image
            import io

            img = Image.open(io.BytesIO(img_bytes))

            # 获取详细结果
            data = pytesseract.image_to_data(
                img, lang=language, output_type=pytesseract.Output.DICT
            )

            # 按 block 分组
            block_map: Dict[int, List] = {}
            for i in range(len(data["text"])):
                block_num = data["block_num"][i]
                if block_num not in block_map:
                    block_map[block_num] = []
                text = data["text"][i].strip()
                if text:
                    block_map[block_num].append({
                        "text": text,
                        "conf": float(data["conf"][i]),
                        "left": data["left"][i],
                        "top": data["top"][i],
                        "width": data["width"][i],
                        "height": data["height"][i],
                    })

            for block_num, items in block_map.items():
                if not items:
                    continue
                text = " ".join(item["text"] for item in items)
                avg_conf = sum(item["conf"] for item in items) / len(items) / 100.0
                x = min(item["left"] for item in items)
                y = min(item["top"] for item in items)
                w = max(item["left"] + item["width"] for item in items) - x
                h = max(item["top"] + item["height"] for item in items) - y

                blocks.append(OCRBlock(
                    text=text,
                    confidence=avg_conf,
                    bbox=(x, y, w, h),
                    block_type=self._classify_block(text, items),
                    line_count=text.count("\n") + 1,
                ))

        except ImportError:
            self.logger.error("pytesseract 不可用")
            # 备用方案：简单文本提取
            blocks.append(OCRBlock(
                text="[OCR 引擎不可用，请安装 tesseract]",
                confidence=0.0,
            ))

        return blocks

    def _run_tesseract_on_file(self, file_path: str, language: str) -> List[OCRBlock]:
        """直接对文件运行 Tesseract"""
        try:
            import pytesseract
            from PIL import Image

            img = Image.open(file_path)
            text = pytesseract.image_to_string(img, lang=language)

            return [OCRBlock(
                text=text.strip(),
                confidence=0.8,
                block_type="text",
            )]
        except Exception as e:
            self.logger.error(f"文件 OCR 失败: {e}")
            return [OCRBlock(text="", confidence=0.0)]

    def _classify_block(self, text: str, items: List[Dict]) -> str:
        """识别文本块类型"""
        # 简单启发式分类
        if len(items) > 3:
            # 检查是否对齐（可能是表格）
            lefts = [item["left"] for item in items]
            unique_lefts = len(set(lefts))
            if unique_lefts >= 3:
                return "table"

        # 检查是否是标题（字号较大）
        avg_height = sum(item["height"] for item in items) / len(items)
        if avg_height > 30 and len(text) < 100:
            return "header"

        return "text"
