"""
CORTEX CLI — 命令行界面

用法:
    python3 cli.py analyze <file>      分析单个文档
    python3 cli.py batch <directory>   批量分析
    python3 cli.py query <entity>      查询实体
    python3 cli.py qa <question>       自然语言问答
    python3 cli.py status              查看状态
    python3 cli.py agents              列出 Agent
    python3 cli.py serve               启动 API 服务
"""

import os
import sys
import json
import asyncio
import argparse
import time
from pathlib import Path

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.orchestrator import Orchestrator
from core.config import CortexConfig, get_config


def create_orchestrator() -> Orchestrator:
    """创建并初始化编排器"""
    config = get_config()
    orch = Orchestrator(config)

    # 注册所有 Agent
    from agents import (
        IngestionAgent, OCRAgent, ParserAgent, NLUnderstandingAgent,
        EntityExtractor, RelationExtractor, KnowledgeGraphBuilder,
        InsightGenerator, ValidatorAgent, ReportGenerator, QAAgent,
    )

    agents_map = {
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

    for name, agent in agents_map.items():
        orch.registry.register(name, agent)

    return orch


def cmd_analyze(args):
    """分析单个文档"""
    if not os.path.exists(args.file):
        print(f"❌ 文件不存在: {args.file}")
        return 1

    print(f"📄 开始分析: {args.file}")
    start = time.time()

    orch = create_orchestrator()
    pipeline_id = orch.build_pipeline(args.file)

    print(f"🔧 流水线 ID: {pipeline_id}")
    print(f"⏳ 正在执行 12 Agent DAG 流水线...")

    result = asyncio.run(orch.execute(pipeline_id, args.query))

    duration = time.time() - start

    if result.success:
        print(f"✅ 分析完成 ({duration:.1f}s)")
        print(f"   耗时: {result.duration_seconds:.1f}s")
        print(f"   Token: {result.metrics.total_tokens:,}" if result.metrics else "")

        if result.output_report:
            summary = result.output_report.get("summary", {})
            print(f"   文档: {summary.get('documents', 0)}")
            print(f"   实体: {summary.get('entities', 0)}")
            print(f"   关系: {summary.get('relations', 0)}")
            print(f"   洞察: {summary.get('insights', 0)}")
            print(f"   质量: {summary.get('quality_score', 0):.1f}/100")

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
            print(f"📁 结果已保存: {args.output}")

        return 0
    else:
        print(f"❌ 分析失败: {', '.join(result.errors)}")
        return 1


def cmd_batch(args):
    """批量分析"""
    if not os.path.isdir(args.directory):
        print(f"❌ 目录不存在: {args.directory}")
        return 1

    files = [str(f) for f in Path(args.directory).iterdir() if f.is_file()]
    if not files:
        print(f"❌ 目录为空: {args.directory}")
        return 1

    print(f"📁 批量分析: {len(files)} 个文件")
    start = time.time()

    orch = create_orchestrator()
    results = asyncio.run(orch.execute_batch(files))

    duration = time.time() - start
    success = sum(1 for r in results if r.success)

    print(f"✅ 批量分析完成 ({duration:.1f}s)")
    print(f"   成功: {success}/{len(results)}")
    print(f"   总耗时: {duration:.1f}s")

    return 0 if success == len(results) else 1


def cmd_query(args):
    """查询实体"""
    orch = create_orchestrator()

    # 先加载数据
    if args.data:
        with open(args.data, "r", encoding="utf-8") as f:
            data = json.load(f)
        orch.context_bus.set("all_entities", data.get("entities", []))
        orch.context_bus.set("all_relations", data.get("relations", []))
        orch.context_bus.set("knowledge_graph", data.get("knowledge_graph", {}))

    kg_builder = orch.registry.get("KnowledgeGraphBuilder")
    if not kg_builder:
        print("❌ 知识图谱未初始化")
        return 1

    result = kg_builder.query_entity(args.entity)
    if result:
        print(f"🔍 实体: {result['entity']['label']}")
        print(f"   类型: {result['entity']['type']}")
        print(f"   邻居: {len(result.get('neighbors', []))} 个")
        for neighbor in result.get("neighbors", [])[:5]:
            print(f"     - {neighbor['label']} ({neighbor['type']})")
    else:
        print(f"❌ 未找到实体: {args.entity}")
        # 搜索
        results = kg_builder.search(args.entity)
        if results:
            print(f"💡 相似实体:")
            for r in results[:5]:
                print(f"     - {r['label']} ({r['type']})")

    return 0


def cmd_status(args):
    """查看状态"""
    orch = create_orchestrator()
    pipelines = orch.list_pipelines()

    if not pipelines:
        print("📊 无活跃流水线")
    else:
        print(f"📊 活跃流水线: {len(pipelines)}")
        for p in pipelines:
            print(f"   [{p['state']}] {p['pipeline_id']} - {p.get('document_path', '')}")

    return 0


def cmd_agents(args):
    """列出 Agent"""
    orch = create_orchestrator()
    agents = orch.get_registered_agents()

    print(f"🤖 已注册 Agent: {len(agents)}")
    for name in agents:
        print(f"   - {name}")

    return 0


def cmd_serve(args):
    """启动 API 服务"""
    import uvicorn
    config = get_config()
    print(f"🚀 启动 CORTEX API 服务...")
    print(f"   地址: http://{config.server.host}:{config.server.port}")
    print(f"   文档: http://{config.server.host}:{config.server.port}/docs")

    uvicorn.run(
        "api.server:app",
        host=args.host or config.server.host,
        port=args.port or config.server.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def cmd_test(args):
    """运行测试"""
    import subprocess
    test_path = os.path.join(os.path.dirname(__file__), "tests")
    cmd = ["python3", "-m", "pytest", test_path, "-v"]
    if args.coverage:
        cmd.extend(["--cov=.", "--cov-report=html"])
    result = subprocess.run(cmd, cwd=os.path.dirname(__file__))
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description="CORTEX — AI 文档智能分析平台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="分析单个文档")
    p_analyze.add_argument("file", help="文档文件路径")
    p_analyze.add_argument("-q", "--query", help="可选的自然语言查询")
    p_analyze.add_argument("-o", "--output", help="结果输出路径")

    # batch
    p_batch = subparsers.add_parser("batch", help="批量分析")
    p_batch.add_argument("directory", help="文档目录路径")

    # query
    p_query = subparsers.add_parser("query", help="查询实体")
    p_query.add_argument("entity", help="实体名称")
    p_query.add_argument("-d", "--data", help="数据文件路径")

    # status
    subparsers.add_parser("status", help="查看状态")

    # agents
    subparsers.add_parser("agents", help="列出 Agent")

    # serve
    p_serve = subparsers.add_parser("serve", help="启动 API 服务")
    p_serve.add_argument("--host", help="监听地址")
    p_serve.add_argument("--port", type=int, help="监听端口")
    p_serve.add_argument("--reload", action="store_true", help="热重载")

    # test
    p_test = subparsers.add_parser("test", help="运行测试")
    p_test.add_argument("--coverage", action="store_true", help="生成覆盖率报告")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    handlers = {
        "analyze": cmd_analyze,
        "batch": cmd_batch,
        "query": cmd_query,
        "status": cmd_status,
        "agents": cmd_agents,
        "serve": cmd_serve,
        "test": cmd_test,
    }

    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
