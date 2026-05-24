"""
CORTEX Agent #3: ParserAgent — 结构化文档解析

职责:
- PDF 文本/表格提取
- DOCX 段落/表格/样式解析
- XLSX/CSV 数据结构化
- HTML 内容提取
- 表单字段识别
- 文档结构树构建
"""

import os
import re
import csv
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

from .agent_base import BaseAgent, AgentResult

logger = logging.getLogger("cortex.agent.parser")


@dataclass
class ParseBlock:
    """解析块"""
    block_type: str  # paragraph / table / heading / list / form_field / image / code
    content: Any     # 文本字符串或表格数据（List[List[str]]）
    level: int = 0   # 标题级别 / 嵌套层级
    metadata: Dict = field(default_factory=dict)
    page: Optional[int] = None
    position: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "type": self.block_type,
            "content": self.content if self.block_type != "table" else f"[表格 {len(self.content)}行]",
            "level": self.level,
            "page": self.page,
            "metadata": self.metadata,
        }

    def get_text(self) -> str:
        """获取纯文本"""
        if self.block_type == "table":
            return "\n".join(
                " | ".join(str(cell) for cell in row) for row in self.content
            )
        return str(self.content)


@dataclass
class ParsedDocument:
    """解析后的文档"""
    source_file: str
    format_type: str
    blocks: List[ParseBlock]
    raw_text: str
    tables: List[List[List[str]]]
    headings: List[Dict[str, Any]]
    form_fields: Dict[str, str]
    metadata: Dict[str, Any]
    total_chars: int
    total_pages: int
    parse_time_ms: float

    def to_dict(self) -> dict:
        return {
            "source_file": self.source_file,
            "format_type": self.format_type,
            "blocks_count": len(self.blocks),
            "tables_count": len(self.tables),
            "headings_count": len(self.headings),
            "form_fields_count": len(self.form_fields),
            "total_chars": self.total_chars,
            "total_pages": self.total_pages,
            "parse_time_ms": round(self.parse_time_ms, 1),
        }

    def get_full_text(self) -> str:
        """获取完整文本"""
        return self.raw_text

    def get_table_text(self) -> str:
        """获取表格文本"""
        parts = []
        for i, table in enumerate(self.tables):
            parts.append(f"--- 表格 {i+1} ---")
            for row in table:
                parts.append(" | ".join(str(cell) for cell in row))
        return "\n".join(parts)


class ParserAgent(BaseAgent):
    """
    文档解析 Agent

    支持格式:
    - PDF: PyMuPDF 文本提取 + 表格检测
    - DOCX: python-docx 段落/表格/样式
    - XLSX: openpyxl 数据结构化
    - CSV: csv 模块解析
    - HTML: BeautifulSoup 内容提取
    - TXT/MD: 纯文本 + Markdown 结构
    """

    def __init__(self):
        super().__init__(
            name="ParserAgent",
            description="结构化解析·表格/表单/段落提取·文档结构树"
        )

    async def execute(self, context_bus: Any, config: Any) -> Dict[str, Any]:
        """执行文档解析"""
        documents = context_bus.get("documents", [])
        if not documents:
            return {"status": "no_documents", "results": []}

        parse_results = []

        for doc_meta in documents:
            file_path = doc_meta["file_path"]
            ext = doc_meta.get("file_extension", "")

            try:
                parsed = await self._parse_document(file_path, ext, config)
                parse_results.append(parsed.to_dict())

                # 存储解析结果到上下文
                stem = Path(file_path).stem
                context_bus.set(f"parsed_{stem}", parsed.to_dict(), source=self.name)
                context_bus.set(f"text_{stem}", parsed.get_full_text(), source=self.name)

            except Exception as e:
                self.logger.error(f"解析失败: {file_path} - {e}")
                parse_results.append({
                    "source_file": file_path,
                    "error": str(e),
                })

        summary = {
            "total_parsed": len(parse_results),
            "successful": sum(1 for r in parse_results if "error" not in r),
            "total_tables": sum(r.get("tables_count", 0) for r in parse_results),
            "results": parse_results,
        }

        context_bus.set("parse_results", parse_results, source=self.name)
        return summary

    async def _parse_document(self, file_path: str, ext: str,
                              config: Any) -> ParsedDocument:
        """解析单个文档"""
        start_time = time.time()

        if ext == ".pdf":
            parsed = self._parse_pdf(file_path, config)
        elif ext in (".docx", ".doc"):
            parsed = self._parse_docx(file_path)
        elif ext in (".xlsx", ".xls"):
            parsed = self._parse_xlsx(file_path, config)
        elif ext == ".csv":
            parsed = self._parse_csv(file_path)
        elif ext in (".html", ".htm"):
            parsed = self._parse_html(file_path)
        elif ext in (".txt", ".md", ".log"):
            parsed = self._parse_text(file_path, ext)
        elif ext == ".json":
            parsed = self._parse_json(file_path)
        else:
            # 尝试作为文本解析
            parsed = self._parse_text(file_path, ext)

        parsed.parse_time_ms = (time.time() - start_time) * 1000
        return parsed

    def _parse_pdf(self, file_path: str, config: Any) -> ParsedDocument:
        """PDF 解析"""
        blocks = []
        tables = []
        full_text_parts = []
        pages = 0

        try:
            import fitz  # PyMuPDF
            doc = fitz.open(file_path)
            pages = len(doc)

            for page_idx in range(pages):
                page = doc[page_idx]

                # 文本提取
                text = page.get_text()
                if text.strip():
                    # 分段
                    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                    for para in paragraphs:
                        block_type = "heading" if len(para) < 100 and para.isupper() else "paragraph"
                        blocks.append(ParseBlock(
                            block_type=block_type,
                            content=para,
                            page=page_idx + 1,
                        ))
                    full_text_parts.append(text)

                # 表格提取
                if config.pdf_extract_tables:
                    page_tables = self._extract_pdf_tables(page)
                    for table in page_tables:
                        blocks.append(ParseBlock(
                            block_type="table",
                            content=table,
                            page=page_idx + 1,
                        ))
                        tables.append(table)

            doc.close()

        except ImportError:
            self.logger.warning("PyMuPDF 不可用，使用备用 PDF 解析")
            # 简单文本提取
            with open(file_path, "rb") as f:
                content = f.read()
            text = content.decode("latin-1", errors="ignore")
            # 提取可读文本
            readable = re.findall(r"\(([^)]+)\)", text)
            full_text_parts = readable
            blocks = [ParseBlock(block_type="paragraph", content=t) for t in readable if len(t) > 10]

        raw_text = "\n\n".join(full_text_parts)
        headings = [
            {"text": b.content, "level": b.level, "page": b.page}
            for b in blocks if b.block_type == "heading"
        ]

        return ParsedDocument(
            source_file=file_path,
            format_type="pdf",
            blocks=blocks,
            raw_text=raw_text,
            tables=tables,
            headings=headings,
            form_fields={},
            metadata={"pages": pages},
            total_chars=len(raw_text),
            total_pages=pages,
            parse_time_ms=0,
        )

    def _parse_docx(self, file_path: str) -> ParsedDocument:
        """DOCX 解析"""
        blocks = []
        tables = []
        full_text_parts = []

        try:
            from docx import Document
            doc = Document(file_path)

            for element in doc.element.body:
                tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag

                if tag == "p":
                    # 段落
                    para = None
                    for p in doc.paragraphs:
                        if p._element is element:
                            para = p
                            break
                    if para and para.text.strip():
                        style_name = para.style.name if para.style else ""
                        block_type = "heading" if "Heading" in style_name else "paragraph"
                        level = 0
                        if "Heading" in style_name:
                            try:
                                level = int(style_name[-1])
                            except ValueError:
                                level = 1
                        blocks.append(ParseBlock(
                            block_type=block_type,
                            content=para.text,
                            level=level,
                        ))
                        full_text_parts.append(para.text)

                elif tag == "tbl":
                    # 表格
                    for table in doc.tables:
                        table_data = []
                        for row in table.rows:
                            row_data = [cell.text.strip() for cell in row.cells]
                            table_data.append(row_data)
                        if table_data:
                            blocks.append(ParseBlock(
                                block_type="table",
                                content=table_data,
                            ))
                            tables.append(table_data)

        except ImportError:
            self.logger.error("python-docx 不可用")
            raw = Path(file_path).read_text(errors="ignore")
            blocks = [ParseBlock(block_type="paragraph", content=raw)]
            full_text_parts = [raw]

        raw_text = "\n\n".join(full_text_parts)
        headings = [
            {"text": b.content, "level": b.level}
            for b in blocks if b.block_type == "heading"
        ]

        return ParsedDocument(
            source_file=file_path,
            format_type="docx",
            blocks=blocks,
            raw_text=raw_text,
            tables=tables,
            headings=headings,
            form_fields={},
            metadata={},
            total_chars=len(raw_text),
            total_pages=1,
            parse_time_ms=0,
        )

    def _parse_xlsx(self, file_path: str, config: Any) -> ParsedDocument:
        """XLSX 解析"""
        blocks = []
        tables = []
        full_text_parts = []

        try:
            from openpyxl import load_workbook
            wb = load_workbook(file_path, read_only=True, data_only=True)

            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                table_data = []
                row_count = 0

                for row in ws.iter_rows(values_only=True):
                    if row_count >= config.xlsx_max_rows:
                        break
                    row_strs = [str(cell) if cell is not None else "" for cell in row]
                    if any(s.strip() for s in row_strs):
                        table_data.append(row_strs)
                        row_count += 1

                if table_data:
                    blocks.append(ParseBlock(
                        block_type="table",
                        content=table_data,
                        metadata={"sheet": sheet_name, "rows": len(table_data)},
                    ))
                    tables.append(table_data)

                    # 文本化
                    header = " | ".join(str(c) for c in table_data[0]) if table_data else ""
                    full_text_parts.append(f"[工作表: {sheet_name}]\n{header}")

            wb.close()

        except ImportError:
            self.logger.error("openpyxl 不可用")
            # 尝试 CSV 兼容
            try:
                return self._parse_csv(file_path)
            except:
                pass

        raw_text = "\n".join(full_text_parts)

        return ParsedDocument(
            source_file=file_path,
            format_type="xlsx",
            blocks=blocks,
            raw_text=raw_text,
            tables=tables,
            headings=[],
            form_fields={},
            metadata={"sheets": len(tables)},
            total_chars=len(raw_text),
            total_pages=len(tables),
            parse_time_ms=0,
        )

    def _parse_csv(self, file_path: str) -> ParsedDocument:
        """CSV 解析"""
        rows = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                rows.append(row)

        table = [rows] if rows else []
        raw_text = "\n".join(" | ".join(row) for row in rows)

        return ParsedDocument(
            source_file=file_path,
            format_type="csv",
            blocks=[ParseBlock(block_type="table", content=rows)],
            raw_text=raw_text,
            tables=table,
            headings=[],
            form_fields={},
            metadata={"rows": len(rows), "columns": len(rows[0]) if rows else 0},
            total_chars=len(raw_text),
            total_pages=1,
            parse_time_ms=0,
        )

    def _parse_html(self, file_path: str) -> ParsedDocument:
        """HTML 解析"""
        blocks = []
        full_text_parts = []

        try:
            from bs4 import BeautifulSoup
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")

            # 提取标题
            for i in range(1, 7):
                for h in soup.find_all(f"h{i}"):
                    blocks.append(ParseBlock(
                        block_type="heading",
                        content=h.get_text().strip(),
                        level=i,
                    ))

            # 提取段落
            for p in soup.find_all("p"):
                text = p.get_text().strip()
                if text:
                    blocks.append(ParseBlock(
                        block_type="paragraph",
                        content=text,
                    ))
                    full_text_parts.append(text)

            # 提取表格
            for table in soup.find_all("table"):
                table_data = []
                for tr in table.find_all("tr"):
                    row = [td.get_text().strip() for td in tr.find_all(["td", "th"])]
                    if row:
                        table_data.append(row)
                if table_data:
                    blocks.append(ParseBlock(block_type="table", content=table_data))

            # 提取列表
            for ul in soup.find_all(["ul", "ol"]):
                items = [li.get_text().strip() for li in ul.find_all("li")]
                if items:
                    blocks.append(ParseBlock(block_type="list", content=items))

        except ImportError:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            # 简单去标签
            text = re.sub(r"<[^>]+>", " ", content)
            text = re.sub(r"\s+", " ", text).strip()
            blocks = [ParseBlock(block_type="paragraph", content=text)]
            full_text_parts = [text]

        raw_text = "\n".join(full_text_parts)

        return ParsedDocument(
            source_file=file_path,
            format_type="html",
            blocks=blocks,
            raw_text=raw_text,
            tables=[b.content for b in blocks if b.block_type == "table"],
            headings=[{"text": b.content, "level": b.level} for b in blocks if b.block_type == "heading"],
            form_fields={},
            metadata={},
            total_chars=len(raw_text),
            total_pages=1,
            parse_time_ms=0,
        )

    def _parse_text(self, file_path: str, ext: str) -> ParsedDocument:
        """纯文本/Markdown 解析"""
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        blocks = []
        full_text = content

        if ext == ".md":
            # Markdown 结构解析
            lines = content.split("\n")
            current_para = []

            for line in lines:
                if line.startswith("#"):
                    # 保存之前的段落
                    if current_para:
                        blocks.append(ParseBlock(
                            block_type="paragraph",
                            content="\n".join(current_para),
                        ))
                        current_para = []

                    # 标题
                    level = len(line) - len(line.lstrip("#"))
                    blocks.append(ParseBlock(
                        block_type="heading",
                        content=line.lstrip("#").strip(),
                        level=level,
                    ))
                elif line.startswith("- ") or line.startswith("* "):
                    if current_para:
                        blocks.append(ParseBlock(
                            block_type="paragraph",
                            content="\n".join(current_para),
                        ))
                        current_para = []
                    blocks.append(ParseBlock(
                        block_type="list",
                        content=line.lstrip("-* ").strip(),
                    ))
                elif line.strip():
                    current_para.append(line)
                else:
                    if current_para:
                        blocks.append(ParseBlock(
                            block_type="paragraph",
                            content="\n".join(current_para),
                        ))
                        current_para = []

            if current_para:
                blocks.append(ParseBlock(
                    block_type="paragraph",
                    content="\n".join(current_para),
                ))
        else:
            # 简单文本
            paragraphs = content.split("\n\n")
            for para in paragraphs:
                if para.strip():
                    blocks.append(ParseBlock(
                        block_type="paragraph",
                        content=para.strip(),
                    ))

        return ParsedDocument(
            source_file=file_path,
            format_type=ext.lstrip("."),
            blocks=blocks,
            raw_text=full_text,
            tables=[],
            headings=[{"text": b.content, "level": b.level} for b in blocks if b.block_type == "heading"],
            form_fields={},
            metadata={},
            total_chars=len(full_text),
            total_pages=1,
            parse_time_ms=0,
        )

    def _parse_json(self, file_path: str) -> ParsedDocument:
        """JSON 解析"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 转为可读文本
        raw_text = json.dumps(data, ensure_ascii=False, indent=2)

        blocks = [ParseBlock(
            block_type="paragraph",
            content=raw_text[:5000],  # 截断
            metadata={"format": "json"},
        )]

        return ParsedDocument(
            source_file=file_path,
            format_type="json",
            blocks=blocks,
            raw_text=raw_text,
            tables=[],
            headings=[],
            form_fields={},
            metadata={"json_keys": list(data.keys()) if isinstance(data, dict) else []},
            total_chars=len(raw_text),
            total_pages=1,
            parse_time_ms=0,
        )

    def _extract_pdf_tables(self, page) -> List[List[List[str]]]:
        """从 PDF 页面提取表格（简化版）"""
        tables = []
        try:
            # PyMuPDF 表格提取
            tab_finder = page.find_tables()
            for tab in tab_finder.tables:
                table_data = []
                for row in tab.extract():
                    row_data = [str(cell).strip() if cell else "" for cell in row]
                    table_data.append(row_data)
                if table_data:
                    tables.append(table_data)
        except Exception:
            pass  # 表格提取失败不是致命错误
        return tables
