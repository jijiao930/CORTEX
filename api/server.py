"""
CORTEX API 服务 — FastAPI REST 接口

端点:
- POST /api/v1/analyze — 单文档分析
- POST /api/v1/analyze/batch — 批量分析
- GET /api/v1/status — 流水线状态
- GET /api/v1/knowledge/query — 知识图谱查询
- GET /api/v1/knowledge/graph — 导出图谱
- POST /api/v1/qa — 自然语言问答
- GET /api/v1/documents — 已处理文档
- GET /api/v1/insights — 洞察列表
- GET /health — 健康检查
"""

import os
import time
import uuid
import asyncio
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core.orchestrator import Orchestrator, PipelineResult
from core.config import CortexConfig, get_config

logger = logging.getLogger("cortex.api")

# 创建 FastAPI 应用
app = FastAPI(
    title="CORTEX — AI 文档智能分析平台",
    description="12 Agent × 8 DAG · 任何文档 → 结构化数据 → 知识图谱 → 洞察报告",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局状态
orchestrator: Optional[Orchestrator] = None
pipeline_results: Dict[str, Dict] = {}


# === 请求/响应模型 ===

class AnalyzeRequest(BaseModel):
    """单文档分析请求"""
    document_path: str = Field(..., description="文档文件路径")
    query: Optional[str] = Field(None, description="可选的自然语言查询")

class BatchAnalyzeRequest(BaseModel):
    """批量分析请求"""
    directory: Optional[str] = Field(None, description="文档目录路径")
    file_paths: Optional[List[str]] = Field(None, description="文件路径列表")

class QARequest(BaseModel):
    """问答请求"""
    question: str = Field(..., description="自然语言问题")
    pipeline_id: Optional[str] = Field(None, description="指定流水线 ID")

class KnowledgeQueryRequest(BaseModel):
    """知识查询"""
    entity: str = Field(..., description="实体名称")
    depth: int = Field(2, description="查询深度")


# === 生命周期 ===

@app.on_event("startup")
async def startup():
    """启动时初始化"""
    global orchestrator
    config = get_config()
    orchestrator = Orchestrator(config)

    # 动态注册所有 Agent
    from agents import (
        IngestionAgent, OCRAgent, ParserAgent, NLUnderstandingAgent,
        EntityExtractor, RelationExtractor, KnowledgeGraphBuilder,
        InsightGenerator, ValidatorAgent, ReportGenerator, QAAgent,
    )

    agents = {
        "IngestionAgent": IngestionAgent(),
        "OCRAgent": OCRAgent(),
        "ParserAgent": ParserAgent(),
        "NLUnderstandingAgent": NLUnderstandingAgent(),
        "EntityExtractor": EntityExtractor(),
        "RelationExtractor": RelationExtractor(),
        "KnowledgeGraphBuilder": KnowledgeGraphBuilder(),
        "InsightGenerator": InsightGenerator(),
        "ValidatorAgent": ValidatorAgent(),
        "ReportGenerator": ReportGenerator(),
        "Q&AAgent": QAAgent(),
    }

    for name, agent in agents.items():
        orchestrator.registry.register(name, agent)

    # 创建临时目录
    os.makedirs(config.server.temp_dir, exist_ok=True)
    os.makedirs(config.server.output_dir, exist_ok=True)

    logger.info(f"CORTEX API 启动完成，注册 {len(agents)} 个 Agent")


@app.on_event("shutdown")
async def shutdown():
    logger.info("CORTEX API 关闭")


# === 端点 ===

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "service": "CORTEX",
        "version": "1.0.0",
        "timestamp": time.time(),
        "agents_registered": len(orchestrator.get_registered_agents()) if orchestrator else 0,
    }


@app.post("/api/v1/analyze")
async def analyze_document(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    """单文档分析"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    # 验证文件存在
    if not os.path.exists(request.document_path):
        raise HTTPException(404, f"文件不存在: {request.document_path}")

    # 构建流水线
    pipeline_id = orchestrator.build_pipeline(request.document_path)

    # 异步执行
    background_tasks.add_task(
        _execute_pipeline, pipeline_id, request.query
    )

    return {
        "pipeline_id": pipeline_id,
        "status": "started",
        "document": request.document_path,
        "message": "分析已启动，请通过 /api/v1/status 查询进度",
    }


@app.post("/api/v1/analyze/batch")
async def analyze_batch(request: BatchAnalyzeRequest, background_tasks: BackgroundTasks):
    """批量分析"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    # 收集文件列表
    file_paths = []
    if request.directory:
        if not os.path.isdir(request.directory):
            raise HTTPException(404, f"目录不存在: {request.directory}")
        for f in Path(request.directory).iterdir():
            if f.is_file():
                file_paths.append(str(f))
    elif request.file_paths:
        file_paths = request.file_paths
    else:
        raise HTTPException(400, "请提供 directory 或 file_paths")

    if not file_paths:
        raise HTTPException(400, "未找到可处理的文件")

    # 批量构建流水线
    pipeline_ids = []
    for path in file_paths:
        if os.path.exists(path):
            pid = orchestrator.build_pipeline(path)
            pipeline_ids.append(pid)
            background_tasks.add_task(_execute_pipeline, pid, None)

    return {
        "pipeline_ids": pipeline_ids,
        "total_files": len(pipeline_ids),
        "status": "started",
    }


@app.get("/api/v1/status")
async def get_status(pipeline_id: Optional[str] = None):
    """获取流水线状态"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    if pipeline_id:
        status = orchestrator.get_pipeline_status(pipeline_id)
        if not status:
            raise HTTPException(404, f"流水线不存在: {pipeline_id}")

        # 附加结果
        result = orchestrator.get_result(pipeline_id)
        if result:
            status["result"] = result

        return status

    # 返回所有流水线
    return {
        "pipelines": orchestrator.list_pipelines(),
        "total": len(orchestrator.list_pipelines()),
    }


@app.get("/api/v1/result/{pipeline_id}")
async def get_result(pipeline_id: str):
    """获取分析结果"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    result = orchestrator.get_result(pipeline_id)
    if not result:
        raise HTTPException(404, f"结果不存在: {pipeline_id}")

    # 附加完整报告
    if pipeline_id in pipeline_results:
        full_result = pipeline_results[pipeline_id]
        result["report"] = full_result.get("report")
        result["knowledge_graph"] = full_result.get("knowledge_graph")
        result["insights"] = full_result.get("insights")

    return result


@app.post("/api/v1/qa")
async def question_answer(request: QARequest):
    """自然语言问答"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    # 查找目标流水线
    target_pid = request.pipeline_id
    if not target_pid:
        # 使用最近完成的流水线
        pipelines = orchestrator.list_pipelines()
        completed = [p for p in pipelines if p.get("state") == "completed"]
        if not completed:
            raise HTTPException(400, "没有已完成的流水线可供查询")
        target_pid = completed[-1]["pipeline_id"]

    # 设置查询到上下文
    orchestrator.context_bus.set("query", request.question, source="api")

    # 获取知识图谱数据
    kg_data = orchestrator.context_bus.get("knowledge_graph", {})
    entities = orchestrator.context_bus.get("all_entities", [])
    relations = orchestrator.context_bus.get("all_relations", [])

    # 使用 Q&A Agent
    from agents import QAAgent
    qa_agent = QAAgent()

    # 执行问答
    result = await qa_agent.run(orchestrator.context_bus, orchestrator.config)

    return {
        "question": request.question,
        "pipeline_id": target_pid,
        "result": result.data if result.success else {"error": result.error},
    }


@app.get("/api/v1/knowledge/query")
async def knowledge_query(entity: str, depth: int = 2):
    """知识图谱实体查询"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    kg_builder = orchestrator.registry.get("KnowledgeGraphBuilder")
    if not kg_builder:
        raise HTTPException(500, "知识图谱未初始化")

    result = kg_builder.query_entity(entity)
    if not result:
        # 尝试模糊搜索
        results = kg_builder.search(entity)
        return {
            "exact_match": False,
            "entity": entity,
            "suggestions": results,
        }

    return result


@app.get("/api/v1/knowledge/graph")
async def export_graph(format: str = "json"):
    """导出知识图谱"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    kg_data = orchestrator.context_bus.get("knowledge_graph", {})
    if not kg_data:
        raise HTTPException(404, "知识图谱为空")

    if format == "json":
        return kg_data
    else:
        raise HTTPException(400, f"不支持的格式: {format}，可选: json")


@app.get("/api/v1/documents")
async def list_documents():
    """已处理文档列表"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    documents = orchestrator.context_bus.get("documents", [])
    return {
        "documents": documents,
        "total": len(documents),
    }


@app.get("/api/v1/insights")
async def list_insights():
    """洞察列表"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    insights = orchestrator.context_bus.get("insights", [])
    return {
        "insights": insights,
        "total": len(insights),
    }


@app.get("/api/v1/agents")
async def list_agents():
    """Agent 列表"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    return {
        "agents": orchestrator.get_registered_agents(),
        "total": len(orchestrator.get_registered_agents()),
    }


@app.get("/api/v1/metrics")
async def get_metrics():
    """系统指标"""
    if not orchestrator:
        raise HTTPException(500, "服务未初始化")

    return {
        "context_bus": orchestrator.context_bus.get_stats(),
        "pipelines": {
            "total": len(orchestrator._active_pipelines),
            "completed": sum(
                1 for sm in orchestrator._active_pipelines.values()
                if sm.is_terminal and sm.state.value == "completed"
            ),
        },
    }


# === 内部函数 ===

async def _execute_pipeline(pipeline_id: str, query: Optional[str]):
    """后台执行流水线"""
    global pipeline_results
    try:
        result = await orchestrator.execute(pipeline_id, query)
        pipeline_results[pipeline_id] = {
            "success": result.success,
            "duration": result.duration_seconds,
            "report": result.output_report,
            "knowledge_graph": result.knowledge_graph,
            "insights": result.insights,
            "errors": result.errors,
        }
        logger.info(f"流水线完成: {pipeline_id} (成功={result.success})")
    except Exception as e:
        logger.error(f"流水线异常: {pipeline_id} - {e}", exc_info=True)
        pipeline_results[pipeline_id] = {
            "success": False,
            "error": str(e),
        }


# === 启动入口 ===

if __name__ == "__main__":
    import uvicorn
    config = get_config()
    uvicorn.run(
        "api.server:app",
        host=config.server.host,
        port=config.server.port,
        reload=False,
        log_level="info",
    )
