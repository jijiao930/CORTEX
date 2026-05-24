# CORTEX 设计文档

## 1. 项目概述

CORTEX 是一个 AI 多Agent文档智能分析平台，通过 12 个专业化 Agent 的 8 层 DAG 协作，实现从文档摄入到知识图谱构建的全链路自动化。

### 1.1 核心价值

- **效率提升**: 人工数天处理 → AI 分钟级完成（~500倍）
- **全链路覆盖**: OCR → 解析 → NLU → 实体 → 关系 → 图谱 → 洞察 → 报告
- **知识积累**: 知识图谱持久化，分析越多越聪明
- **多格式支持**: PDF/DOCX/XLSX/图片/HTML/TXT/CSV

### 1.2 技术创新

1. **12 Agent 协作**: 每个 Agent 专注一个环节，通过 DAG 编排协作
2. **ContextBus 通信**: 发布/订阅模式，Agent 间无缝数据传递
3. **8 层 DAG**: Kahn 拓扑排序，同层并行，异层串行
4. **知识图谱**: NetworkX 图结构，支持实体消歧、关系推理、路径查询

## 2. 架构设计

### 2.1 DAG 流水线

```
Layer 0: Ingestion (文档摄入)
    ↓
Layer 1: OCR + Parser (并行)
    ↓
Layer 2: NLU (语义理解)
    ↓
Layer 3: EntityExtractor + RelationExtractor (并行)
    ↓
Layer 4: KnowledgeGraphBuilder
    ↓
Layer 5: InsightGenerator + Validator (并行)
    ↓
Layer 6: ReportGenerator
    ↓
Layer 7: Q&A Agent (独立查询)
```

### 2.2 数据流

```
文档 → IngestionAgent → {文档元数据}
  → OCR/Parser → {原始文本, 表格}
  → NLU → {摘要, 分类, 情感, 关键词}
  → EntityExtractor → {实体列表}
  → RelationExtractor → {关系三元组}
  → KnowledgeGraphBuilder → {知识图谱}
  → InsightGenerator → {洞察列表}
  → Validator → {质量评分}
  → ReportGenerator → {分析报告}
```

### 2.3 ContextBus

所有 Agent 通过 ContextBus 共享数据:
- `documents`: 文档元数据列表
- `text_{stem}`: 文档文本
- `ocr_text_{stem}`: OCR 文本
- `entities_{stem}`: 实体列表
- `relations_{stem}`: 关系列表
- `knowledge_graph`: 知识图谱
- `insights`: 洞察列表
- `report`: 分析报告

## 3. Agent 设计

### 3.1 BaseAgent 接口

```python
class BaseAgent(ABC):
    async def prepare(context_bus, config) -> bool
    async def execute(context_bus, config) -> Any
    async def cleanup()
    async def run(context_bus, config) -> AgentResult
```

### 3.2 AgentResult

```python
@dataclass
class AgentResult:
    agent_name: str
    success: bool
    data: Any
    error: Optional[str]
    duration_ms: float
    token_usage: int
```

## 4. 知识图谱设计

### 4.1 节点 (KGNode)

- `node_id`: 稳定的 MD5 哈希
- `label`: 显示标签
- `node_type`: PERSON/ORG/DATE/MONEY/LOCATION/...
- `properties`: 附加属性
- `mention_count`: 出现次数
- `confidence`: 置信度

### 4.2 边 (KGEdge)

- `source_id` / `target_id`: 节点 ID
- `relation_type`: 关系类型
- `weight`: 权重
- `evidence`: 证据列表

### 4.3 查询能力

- 实体查找: `get_node(id)`
- 邻居查询: `get_neighbors(id, direction)`
- 路径搜索: `find_path(start, end)`
- 子图提取: `subgraph = get_subgraph(id, depth=2)`

## 5. API 设计

### 5.1 RESTful 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | /api/v1/analyze | 单文档分析 |
| POST | /api/v1/analyze/batch | 批量分析 |
| GET | /api/v1/status | 流水线状态 |
| GET | /api/v1/result/{id} | 获取结果 |
| POST | /api/v1/qa | 自然语言问答 |
| GET | /api/v1/knowledge/query | 图谱查询 |
| GET | /api/v1/knowledge/graph | 图谱导出 |
| GET | /api/v1/documents | 文档列表 |
| GET | /api/v1/insights | 洞察列表 |
| GET | /api/v1/agents | Agent 列表 |
| GET | /api/v1/metrics | 系统指标 |
| GET | /health | 健康检查 |

## 6. 配置管理

### 6.1 配置层级

1. 默认值 (代码内)
2. 配置文件 (`config/settings.json`)
3. 环境变量 (`CORTEX_*`)

### 6.2 配置节

- `model`: AI 模型配置
- `ocr`: OCR 引擎配置
- `parser`: 文档解析配置
- `nlu`: 自然语言理解配置
- `entity`: 实体提取配置
- `knowledge_graph`: 知识图谱配置
- `dag`: DAG 引擎配置
- `server`: API 服务器配置

## 7. 技术栈

| 层面 | 技术 |
|------|------|
| AI 模型 | MiMo V2.5 / DeepSeek / Claude |
| 后端框架 | FastAPI |
| 文档处理 | PyMuPDF / python-docx / openpyxl |
| OCR | Tesseract / PaddleOCR |
| NLP | spaCy / 自研 NER |
| 知识图谱 | NetworkX |
| 数据库 | PostgreSQL + Redis |
| 容器化 | Docker + Docker Compose |
| 监控 | Prometheus + Grafana |

## 8. 性能指标

| 指标 | 目标值 |
|------|--------|
| 单文档分析时间 | < 60s |
| 批量处理吞吐量 | > 100 文档/小时 |
| 知识图谱构建速度 | > 1000 节点/秒 |
| API 响应延迟 | < 200ms |
| 可用性 | > 99.5% |
