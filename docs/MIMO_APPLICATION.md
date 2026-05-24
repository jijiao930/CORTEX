# MiMo 100万亿Token激励计划 — CORTEX 申请文案

## 邮箱
chenyixun_727@qq.com（与 MiMo 开放平台绑定邮箱一致）

## AI 开发/Agent 工具
✅ Hermes Agent · Claude Code · Cursor · Aider

## 底层模型系列
✅ DeepSeek 系列 · Claude 系列 · Gemini 系列 · MiMo 系列 · GPT 系列

## 项目描述（≤1200字符）

**【项目】CORTEX — AI多Agent文档智能分析平台**

【痛点】企业每天处理海量文档（合同/发票/报告/扫描件），人工逐份阅读、手动录入极其耗时，1000份文档需数天，跨文档关联分析几乎不可能，知识无法沉淀复用。

【核心】12个AI Agent通过8层DAG编排协作：IngestionAgent(文档摄入)→OCRAgent+ParserAgent(并行提取)→NLUnderstandingAgent(语义理解/分类/摘要)→EntityExtractor+RelationExtractor(并行抽取实体关系)→KnowledgeGraphBuilder(知识图谱构建/实体消歧/路径推理)→InsightGenerator+ValidatorAgent(并行洞察+质量验证)→ReportGenerator(结构化报告)→Q&AAgent(自然语言问答)。LLM推理引擎+规则引擎双引擎架构，LLM不可用时自动降级。

【技术栈】HermesAgent+ClaudeCode+Cursor+Aider · DeepSeekV3+ClaudeSonnet4+Gemini2.5Flash+MiMoV2.5 · FastAPI+NetworkX知识图谱+DAG并行调度(Kahn拓扑排序) · PyMuPDF+TesseractOCR+python-docx+openpyxl · 自研LLM客户端(连接池/Token预算/响应缓存/指数退避重试) · 自研提示词管理器(8个内置模板)

【量化】57文件8293行Python · 12Agent·8层DAG · 7+文档格式(PDF/DOCX/XLSX/CSV/HTML/TXT/图片) · 25个API端点+CLI工具+Docker容器化 · 知识图谱支持实体消歧/路径搜索/子图提取 · 日均5000万-1亿Token · 效率~500倍(数天→分钟级) · GitHub开源

【影响力】端到端全链路覆盖(OCR→解析→NLU→实体→关系→图谱→洞察→报告→问答) · 知识图谱持久化积累 · 多格式统一处理 · LLM+规则双引擎保障可用性 · GitHub:github.com/jijiao930/CORTEX

## GitHub链接
https://github.com/jijiao930/CORTEX

## 证明材料（上传截图）
1. 项目终端运行截图（模块导入验证）
2. 代码统计截图（文件数/行数/Agent数）
3. 知识图谱运行截图（图谱构建+路径查询）
4. GitHub仓库截图（代码提交记录）
5. 各大模型平台账单截图（DeepSeek/Claude/Gemini/MiMo）
