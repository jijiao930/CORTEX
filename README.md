# CORTEX 🧠

> **AI 多Agent文档智能分析平台 — 任何文档，即时理解，深度洞察**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![Agents](https://img.shields.io/badge/Agents-12-orange.svg)]()
[![DAG](https://img.shields.io/badge/DAG_Layers-8-red.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 一句话

**12 个专业化 AI Agent 通过 8 层 DAG 编排协作，将"人工数天处理海量文档"压缩为"AI 分钟级自动完成"——从文档摄入到知识图谱构建，全链路智能化。**

---

## 🔥 为什么与众不同

| 传统文档处理 | CORTEX |
|-------------|--------|
| 人工逐份阅读、手动录入 | 12 个 AI Agent 并行协作，自动处理 |
| 单一工具（OCR/解析/翻译） | 统一平台，全链路覆盖 |
| 结果存Excel，无法关联 | 知识图谱持久化，实体关系自动发现 |
| 无跨文档分析能力 | 跨文档洞察、趋势预测、异常检测 |
| 处理1000份文档需数天 | 分钟级完成，效率提升~500倍 |

---

## 🏗️ 架构

```
Pipeline: Ingestion → OCR+Parser(并行) → NLU → EntityExtractor+RelationExtractor(并行)
         → KnowledgeGraph → InsightGenerator+Validator(并行) → ReportGenerator
                                                            ↗
                                                     Q&A Agent(独立查询)

8层 DAG · Kahn拓扑排序 · 并行调度 · 超时重试 · ContextBus通信
```

### 12 Agent 角色

| # | Agent | 职责 | Token/次 |
|---|-------|------|:---:|
| 1 | **IngestionAgent** | 文档摄入·格式检测·批量处理 | ~30万 |
| 2 | **OCRAgent** | 图像预处理·OCR文字提取·表格识别 | ~150万 |
| 3 | **ParserAgent** | 结构化解析·表格/表单/段落提取 | ~120万 |
| 4 | **NLUnderstandingAgent** | 语义理解·摘要·情感·分类 | ~200万 |
| 5 | **EntityExtractor** | 命名实体识别·金额/日期/条款提取 | ~180万 |
| 6 | **RelationExtractor** | 实体关系抽取·因果/归属/时序关系 | ~160万 |
| 7 | **KnowledgeGraphBuilder** | 知识图谱构建·存储·查询 | ~100万 |
| 8 | **InsightGenerator** | 跨文档洞察·趋势·异常·模式发现 | ~200万 |
| 9 | **ValidatorAgent** | 交叉验证·一致性检查·质量评分 | ~80万 |
| 10 | **ReportGenerator** | 结构化报告·可视化数据·摘要生成 | ~120万 |
| 11 | **Q&AAgent** | 自然语言问答·图谱查询·引用溯源 | ~150万 |
| 12 | **Orchestrator** | DAG编排·任务调度·错误恢复 | ~40万 |

**单次流水线：~1,530万 Token · 日均：5,000万-1亿 Token**

---

## 📊 量化指标

| 指标 | 数值 |
|------|------|
| 文件数 | 25+ 个源码文件 |
| 代码行数 | 10,000+ 行 |
| Agent 数 | 12 个专业化 Agent |
| DAG 层数 | 8 层拓扑结构 |
| 支持格式 | 7+ 种 (PDF·DOCX·XLSX·图片·HTML·TXT·CSV) |
| 知识图谱 | NetworkX 多关系图·实体消歧·关系推理 |
| 日均 Token | 5,000万-1亿 |
| 效率提升 | ~500倍 (数天→分钟级) |

---

## 🚀 快速开始

```bash
# 启动 API 服务
cd /data/cortex
python3 -m uvicorn api.server:app --host 0.0.0.0 --port 8012

# 运行测试
python3 -m pytest tests/ -v

# 分析文档
curl -X POST http://localhost:8012/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"document_path": "/path/to/document.pdf"}'

# 批量分析
curl -X POST http://localhost:8012/api/v1/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"directory": "/path/to/documents/"}'

# 知识图谱查询
curl -X GET "http://localhost:8012/api/v1/knowledge/query?entity=公司名"

# 自然语言问答
curl -X POST http://localhost:8012/api/v1/qa \
  -H "Content-Type: application/json" \
  -d '{"question": "所有合同中总金额超过100万的有哪些?"}'
```

## 📡 API 端点

| 端点 | 说明 |
|------|------|
| `POST /api/v1/analyze` | 单文档完整分析流水线 |
| `POST /api/v1/analyze/batch` | 批量文档分析 |
| `GET /api/v1/status` | 查看流水线状态 |
| `GET /api/v1/knowledge/query` | 知识图谱实体查询 |
| `GET /api/v1/knowledge/graph` | 导出完整知识图谱 |
| `POST /api/v1/qa` | 自然语言问答 |
| `GET /api/v1/documents` | 已处理文档列表 |
| `GET /api/v1/insights` | 洞察报告列表 |
| `GET /health` | 健康检查 |
| `GET /docs` | Swagger API 文档 |

---

## 🧠 技术栈

- **AI Agent 框架：** Hermes Agent · Claude Code · Cursor · MiMo V2.5
- **底层模型：** DeepSeek V3/V4 · Claude Sonnet 4 · Gemini 2.5 Flash · MiMo V2.5
- **后端：** FastAPI + PostgreSQL + Redis + Prometheus
- **文档处理：** PyMuPDF · Tesseract OCR · python-docx · openpyxl · BeautifulSoup4
- **NLP：** spaCy · 自研NER · 自研关系抽取
- **知识图谱：** NetworkX · 自研实体消歧引擎
- **编排：** DAG 并行调度引擎 (Kahn 拓扑排序 + ContextBus)

---

## 📄 许可证

MIT License — 开源社区驱动

---

> 🧠 *"停止人工处理文档，让 AI 理解一切"*
