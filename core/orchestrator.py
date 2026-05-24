"""
CORTEX 缇排器 — 流水线总控 (LLM 增强版)

负责:
- LLM 客户端生命周期管理
- 提示词模板注册
- 构建 DAG 流水线
- 注册 Agent
- 管理流水线生命周期
- 协调 Agent 间数据流
- 收集执行指标
"""

import asyncio
import time
import uuid
import logging
from typing import Any, Dict, List, Optional, Type

from .dag_engine import DAGEngine, DAGNode, DAGStatus, DAGMetrics
from .context_bus import ContextBus, Message, MessageType
from .state_machine import StateMachine, PipelineState
from .config import CortexConfig, get_config

logger = logging.getLogger("cortex.orchestrator")


class AgentRegistry:
    """Agent 注册表"""

    def __init__(self):
        self._agents: Dict[str, Any] = {}
        self._agent_classes: Dict[str, Type] = {}

    def register(self, name: str, agent_instance: Any):
        self._agents[name] = agent_instance
        logger.info(f"Agent 注册: {name}")

    def register_class(self, name: str, agent_class: Type):
        self._agent_classes[name] = agent_class

    def get(self, name: str) -> Optional[Any]:
        if name not in self._agents and name in self._agent_classes:
            self._agents[name] = self._agent_classes[name]()
        return self._agents.get(name)

    def list_agents(self) -> List[str]:
        return list(set(list(self._agents.keys()) + list(self._agent_classes.keys())))

    def has(self, name: str) -> bool:
        return name in self._agents or name in self._agent_classes

    def get_all_stats(self) -> Dict[str, Dict]:
        return {
            name: agent.get_stats()
            for name, agent in self._agents.items()
            if hasattr(agent, 'get_stats')
        }


class PipelineResult:
    """流水线执行结果"""

    def __init__(self, pipeline_id: str):
        self.pipeline_id = pipeline_id
        self.success = False
        self.metrics: Optional[DAGMetrics] = None
        self.state_history: List[Dict] = []
        self.context_data: Dict[str, Any] = {}
        self.errors: List[str] = []
        self.output_report: Optional[Dict] = None
        self.knowledge_graph: Optional[Dict] = None
        self.insights: Optional[List[Dict]] = None
        self.duration_seconds: float = 0
        self.total_tokens: int = 0
        self.total_llm_calls: int = 0

    def to_dict(self) -> dict:
        return {
            "pipeline_id": self.pipeline_id,
            "success": self.success,
            "duration_seconds": round(self.duration_seconds, 2),
            "total_tokens": self.total_tokens,
            "total_llm_calls": self.total_llm_calls,
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "errors": self.errors,
            "has_report": self.output_report is not None,
            "has_knowledge_graph": self.knowledge_graph is not None,
            "insights_count": len(self.insights) if self.insights else 0,
        }


class Orchestrator:
    """
    CORTEX 流水线编排器 (LLM 增强版)

    新增:
    - LLM 客户端生命周期管理
    - 提示词模板注册
    - Token 使用汇总
    - Agent 性能统计
    """

    def __init__(self, config: Optional[CortexConfig] = None):
        self.config = config or get_config()
        self.registry = AgentRegistry()
        self.context_bus = ContextBus()
        self._active_pipelines: Dict[str, StateMachine] = {}
        self._results: Dict[str, PipelineResult] = {}
        self._llm_client = None
        self._prompt_manager = None
        self._start_time = time.time()

    def _init_llm(self):
        """初始化 LLM 客户端"""
        if self._llm_client is not None:
            return
        try:
            from .llm_client import LLMClient, LLMConfig
            from .prompt_manager import PromptManager

            self._llm_client = LLMClient(LLMConfig(
                api_key=self.config.model.api_key,
                api_base=self.config.model.api_base,
                model=self.config.model.model_name,
                max_tokens=self.config.model.max_tokens,
                temperature=self.config.model.temperature,
            ))
            self._prompt_manager = PromptManager()
            logger.info(f"LLM 客户端初始化成功: {self.config.model.model_name}")
        except Exception as e:
            logger.warning(f"LLM 客户端初始化失败: {e}")

    def build_pipeline(self, document_path: str) -> str:
        pipeline_id = f"pipe_{uuid.uuid4().hex[:12]}"
        state_machine = StateMachine(pipeline_id)
        state_machine.context.document_path = document_path
        self._active_pipelines[pipeline_id] = state_machine
        self._results[pipeline_id] = PipelineResult(pipeline_id)
        logger.info(f"流水线构建: {pipeline_id} -> {document_path}")
        return pipeline_id

    def build_dag(self, pipeline_id: str) -> DAGEngine:
        """构建 8 层 DAG"""
        dag = DAGEngine(
            max_parallel=self.config.dag.max_parallel_tasks,
            task_timeout=self.config.dag.task_timeout_seconds,
        )

        # Layer 0: 文档摄入
        dag.add_node(DAGNode(name="ingestion", agent_name="IngestionAgent", timeout=120))
        # Layer 1: OCR + Parser (并行)
        dag.add_node(DAGNode(name="ocr", agent_name="OCRAgent", dependencies=["ingestion"], timeout=300))
        dag.add_node(DAGNode(name="parser", agent_name="ParserAgent", dependencies=["ingestion"], timeout=180))
        # Layer 2: NLU
        dag.add_node(DAGNode(name="nlu", agent_name="NLUnderstandingAgent", dependencies=["ocr", "parser"], timeout=300))
        # Layer 3: Entity + Relation (并行)
        dag.add_node(DAGNode(name="entity_extraction", agent_name="EntityExtractor", dependencies=["nlu"], timeout=240))
        dag.add_node(DAGNode(name="relation_extraction", agent_name="RelationExtractor", dependencies=["nlu"], timeout=240))
        # Layer 4: Knowledge Graph
        dag.add_node(DAGNode(name="knowledge_graph", agent_name="KnowledgeGraphBuilder", dependencies=["entity_extraction", "relation_extraction"], timeout=180))
        # Layer 5: Insights + Validator (并行)
        dag.add_node(DAGNode(name="insight_generation", agent_name="InsightGenerator", dependencies=["knowledge_graph"], timeout=300))
        dag.add_node(DAGNode(name="validation", agent_name="ValidatorAgent", dependencies=["knowledge_graph"], timeout=120))
        # Layer 6: Report
        dag.add_node(DAGNode(name="report", agent_name="ReportGenerator", dependencies=["insight_generation", "validation"], timeout=180))
        # Layer 7: Q&A (独立)
        dag.add_node(DAGNode(name="qa", agent_name="Q&AAgent", dependencies=["knowledge_graph"], timeout=120,
                             condition=lambda ctx: ctx.get("has_query", False)))

        return dag

    async def execute(self, pipeline_id: str, query: Optional[str] = None) -> PipelineResult:
        state_machine = self._active_pipelines.get(pipeline_id)
        if not state_machine:
            raise ValueError(f"流水线不存在: {pipeline_id}")

        self._init_llm()
        result = self._results[pipeline_id]
        start_time = time.time()

        # 设置上下文
        self.context_bus.set("pipeline_id", pipeline_id, source="orchestrator")
        self.context_bus.set("document_path", state_machine.context.document_path, source="orchestrator")
        if query:
            self.context_bus.set("query", query, source="orchestrator")
            self.context_bus.set("has_query", True, source="orchestrator")

        # 传递 LLM 客户端给所有 Agent
        if self._llm_client:
            self.context_bus.set("_llm_client", self._llm_client, source="orchestrator")
        if self._prompt_manager:
            self.context_bus.set("_prompt_manager", self._prompt_manager, source="orchestrator")

        dag = self.build_dag(pipeline_id)
        state_machine.transition(PipelineState.INITIALIZING, "流水线启动")

        async def execute_agent_task(node: DAGNode) -> Any:
            agent = self.registry.get(node.agent_name)
            if not agent:
                raise RuntimeError(f"Agent 未注册: {node.agent_name}")

            state_map = {
                "ingestion": PipelineState.INGESTING,
                "ocr": PipelineState.PROCESSING, "parser": PipelineState.PROCESSING,
                "nlu": PipelineState.PROCESSING,
                "entity_extraction": PipelineState.EXTRACTING,
                "relation_extraction": PipelineState.EXTRACTING,
                "knowledge_graph": PipelineState.BUILDING_KG,
                "insight_generation": PipelineState.ANALYZING,
                "validation": PipelineState.VALIDATING,
                "report": PipelineState.GENERATING, "qa": PipelineState.ANALYZING,
            }
            target_state = state_map.get(node.name)
            if target_state and state_machine.state != target_state:
                state_machine.transition(target_state, f"Agent: {node.name}")

            logger.info(f"[{pipeline_id}] 执行 Agent: {node.agent_name}")

            agent_result = await agent.run(self.context_bus, self.config)

            if not agent_result.success:
                raise RuntimeError(f"Agent {node.agent_name} 失败: {agent_result.error}")

            self.context_bus.set(f"result_{node.name}", agent_result.data, source=node.agent_name)

            # 汇总 Token
            result.total_tokens += agent_result.token_usage
            result.total_llm_calls += agent_result.llm_calls

            await self.context_bus.emit(
                source=node.agent_name, topic=f"agent.{node.name}.completed",
                payload=agent_result.to_dict(), msg_type=MessageType.EVENT,
            )
            return agent_result.data

        async def on_progress(node_name: str, status: DAGStatus):
            await self.context_bus.emit(
                source="orchestrator", topic="pipeline.progress",
                payload={"node": node_name, "status": status.value, "pipeline_id": pipeline_id},
                msg_type=MessageType.EVENT,
            )

        try:
            metrics = await dag.execute(execute_agent_task, on_progress)
            result.metrics = metrics
            if metrics.failed_tasks == 0:
                state_machine.transition(PipelineState.COMPLETED, "全部完成")
                result.success = True
            else:
                state_machine.transition(PipelineState.FAILED, f"{metrics.failed_tasks} 个任务失败")
                result.errors.append(f"{metrics.failed_tasks} 个 Agent 任务失败")
        except Exception as e:
            logger.error(f"流水线执行异常: {e}", exc_info=True)
            state_machine.transition(PipelineState.FAILED, str(e))
            result.errors.append(str(e))

        result.duration_seconds = time.time() - start_time
        result.state_history = state_machine.get_history_summary()
        result.output_report = self.context_bus.get("result_report")
        result.knowledge_graph = self.context_bus.get("result_knowledge_graph")
        result.insights = self.context_bus.get("result_insight_generation")
        return result

    async def execute_batch(self, document_paths: List[str]) -> List[PipelineResult]:
        results = []
        for path in document_paths:
            pipeline_id = self.build_pipeline(path)
            result = await self.execute(pipeline_id)
            results.append(result)
        return results

    def get_pipeline_status(self, pipeline_id: str) -> Optional[Dict]:
        sm = self._active_pipelines.get(pipeline_id)
        return sm.get_progress() if sm else None

    def list_pipelines(self) -> List[Dict]:
        return [sm.get_progress() for sm in self._active_pipelines.values()]

    def get_result(self, pipeline_id: str) -> Optional[Dict]:
        result = self._results.get(pipeline_id)
        return result.to_dict() if result else None

    def get_registered_agents(self) -> List[str]:
        return self.registry.list_agents()

    def get_system_stats(self) -> Dict:
        uptime = time.time() - self._start_time
        return {
            "uptime_seconds": round(uptime, 1),
            "registered_agents": len(self.registry.list_agents()),
            "active_pipelines": len(self._active_pipelines),
            "completed_pipelines": sum(
                1 for sm in self._active_pipelines.values()
                if sm.state == PipelineState.COMPLETED
            ),
            "agent_stats": self.registry.get_all_stats(),
            "llm_stats": self._llm_client.get_stats() if self._llm_client else None,
            "context_bus_stats": self.context_bus.get_stats(),
        }
