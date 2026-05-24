"""
CORTEX DAG 调度引擎 — 有向无环图并行任务调度

核心功能:
- Kahn 拓扑排序确定执行顺序
- 同层节点并行执行
- 超时检测与自动重试
- 实时状态追踪与指标收集
- ContextBus 驱动的数据流
"""

import asyncio
import time
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set
from collections import defaultdict

logger = logging.getLogger("cortex.dag")


class DAGStatus(Enum):
    """DAG 节点/整体状态"""
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"
    RETRYING = "retrying"


@dataclass
class DAGMetrics:
    """DAG 执行指标"""
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    retried_tasks: int = 0
    total_duration_ms: float = 0
    task_durations: Dict[str, float] = field(default_factory=dict)
    peak_parallelism: int = 0
    token_usage: Dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.completed_tasks / self.total_tasks

    @property
    def total_tokens(self) -> int:
        return sum(self.token_usage.values())

    def to_dict(self) -> dict:
        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
            "retried_tasks": self.retried_tasks,
            "total_duration_ms": self.total_duration_ms,
            "success_rate": f"{self.success_rate:.1%}",
            "peak_parallelism": self.peak_parallelism,
            "total_tokens": self.total_tokens,
            "task_durations": {
                k: f"{v:.0f}ms" for k, v in self.task_durations.items()
            },
        }


@dataclass
class DAGNode:
    """DAG 节点定义"""
    name: str
    agent_name: str
    dependencies: List[str] = field(default_factory=list)
    timeout: int = 300
    max_retries: int = 3
    retry_delay: float = 5.0
    priority: int = 0
    condition: Optional[Callable[[Dict], bool]] = None
    status: DAGStatus = DAGStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    attempts: int = 0
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    @property
    def duration_ms(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time) * 1000
        return None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "agent": self.agent_name,
            "status": self.status.value,
            "dependencies": self.dependencies,
            "attempts": self.attempts,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


@dataclass
class DAGEdge:
    """DAG 边 — 表示数据流依赖"""
    source: str
    target: str
    data_key: Optional[str] = None


class DAGEngine:
    """
    DAG 并行调度引擎

    支持:
    - Kahn 拓扑排序
    - 同层并行执行
    - 超时/重试机制
    - 条件节点（可选执行）
    - 实时指标收集
    """

    def __init__(self, max_parallel: int = 6, task_timeout: int = 300):
        self.nodes: Dict[str, DAGNode] = {}
        self.edges: List[DAGEdge] = []
        self.adjacency: Dict[str, Set[str]] = defaultdict(set)
        self.reverse_adj: Dict[str, Set[str]] = defaultdict(set)
        self.max_parallel = max_parallel
        self.task_timeout = task_timeout
        self.metrics = DAGMetrics()
        self._cancel_event = asyncio.Event()
        self._running_tasks: Dict[str, asyncio.Task] = {}

    def add_node(self, node: DAGNode) -> "DAGEngine":
        """添加节点"""
        self.nodes[node.name] = node
        self.metrics.total_tasks += 1
        return self

    def add_edge(self, source: str, target: str, data_key: Optional[str] = None) -> "DAGEngine":
        """添加边（数据依赖）"""
        self.edges.append(DAGEdge(source, target, data_key))
        self.adjacency[source].add(target)
        self.reverse_adj[target].add(source)
        return self

    def build_from_layers(self, layers: List[List[DAGNode]]) -> "DAGEngine":
        """从层级定义构建 DAG"""
        prev_layer_names = []
        for layer_idx, layer in enumerate(layers):
            for node in layer:
                if not node.dependencies and prev_layer_names:
                    node.dependencies = list(prev_layer_names)
                self.add_node(node)
            for node in layer:
                for dep in node.dependencies:
                    if dep in self.nodes:
                        self.add_edge(dep, node.name)
            prev_layer_names = [n.name for n in layer]
        return self

    def validate(self) -> List[str]:
        """验证 DAG 无环、无悬挂引用"""
        errors = []
        # 检查所有依赖是否存在
        for node in self.nodes.values():
            for dep in node.dependencies:
                if dep not in self.nodes:
                    errors.append(f"节点 '{node.name}' 依赖不存在的节点 '{dep}'")
        # 检查是否有环（DFS）
        if self._has_cycle():
            errors.append("DAG 中存在循环依赖")
        return errors

    def _has_cycle(self) -> bool:
        """DFS 检测环"""
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {name: WHITE for name in self.nodes}

        def dfs(name: str) -> bool:
            color[name] = GRAY
            for neighbor in self.adjacency.get(name, set()):
                if neighbor in self.nodes:
                    if color[neighbor] == GRAY:
                        return True
                    if color[neighbor] == WHITE and dfs(neighbor):
                        return True
            color[name] = BLACK
            return False

        return any(
            dfs(name) for name, c in color.items() if c == WHITE
        )

    def get_ready_nodes(self) -> List[DAGNode]:
        """获取所有可以执行的节点（依赖已完成）"""
        ready = []
        for node in self.nodes.values():
            if node.status != DAGStatus.PENDING:
                continue
            # 检查条件
            if node.condition and not node.condition({}):
                node.status = DAGStatus.SKIPPED
                continue
            # 检查依赖
            all_deps_done = all(
                self.nodes[dep].status == DAGStatus.SUCCESS or
                self.nodes[dep].status == DAGStatus.SKIPPED
                for dep in node.dependencies
                if dep in self.nodes
            )
            if all_deps_done:
                ready.append(node)
        return ready

    def get_layers(self) -> List[List[str]]:
        """获取拓扑排序后的层级"""
        if not self.nodes:
            return []

        # 计算每个节点的层级
        levels: Dict[str, int] = {}
        visited = set()

        def compute_level(name: str) -> int:
            if name in visited:
                return levels.get(name, 0)
            visited.add(name)
            node = self.nodes[name]
            if not node.dependencies:
                levels[name] = 0
                return 0
            max_dep_level = max(
                compute_level(dep) for dep in node.dependencies
                if dep in self.nodes
            )
            levels[name] = max_dep_level + 1
            return levels[name]

        for name in self.nodes:
            compute_level(name)

        # 分组
        layer_map: Dict[int, List[str]] = defaultdict(list)
        for name, level in levels.items():
            layer_map[level].append(name)

        return [layer_map[i] for i in sorted(layer_map.keys())]

    async def execute(
        self,
        task_fn: Callable[[DAGNode], Coroutine[Any, Any, Any]],
        progress_callback: Optional[Callable[[str, DAGStatus], Coroutine]] = None,
    ) -> DAGMetrics:
        """
        执行整个 DAG

        Args:
            task_fn: 异步任务执行函数，接收 DAGNode，返回结果
            progress_callback: 可选的进度回调

        Returns:
            DAGMetrics 执行指标
        """
        errors = self.validate()
        if errors:
            raise ValueError(f"DAG 验证失败: {errors}")

        start_time = time.time()
        self.metrics = DAGMetrics(total_tasks=len(self.nodes))
        semaphore = asyncio.Semaphore(self.max_parallel)

        async def run_node(node: DAGNode):
            """执行单个节点，含重试逻辑"""
            async with semaphore:
                for attempt in range(node.max_retries + 1):
                    node.attempts = attempt + 1
                    node.status = DAGStatus.RUNNING
                    node.start_time = time.time()

                    if progress_callback:
                        await progress_callback(node.name, DAGStatus.RUNNING)

                    try:
                        result = await asyncio.wait_for(
                            task_fn(node),
                            timeout=node.timeout
                        )
                        node.result = result
                        node.status = DAGStatus.SUCCESS
                        node.end_time = time.time()
                        self.metrics.completed_tasks += 1
                        self.metrics.task_durations[node.name] = node.duration_ms

                        if progress_callback:
                            await progress_callback(node.name, DAGStatus.SUCCESS)
                        return

                    except asyncio.TimeoutError:
                        node.error = f"超时 ({node.timeout}s)"
                        node.status = DAGStatus.TIMEOUT
                        logger.warning(f"节点 {node.name} 超时 (尝试 {attempt + 1})")

                    except Exception as e:
                        node.error = str(e)
                        node.status = DAGStatus.FAILED
                        logger.error(f"节点 {node.name} 失败: {e}")

                    # 重试逻辑
                    if attempt < node.max_retries:
                        node.status = DAGStatus.RETRYING
                        self.metrics.retried_tasks += 1
                        await asyncio.sleep(node.retry_delay * (2 ** attempt))
                    else:
                        node.end_time = time.time()
                        self.metrics.failed_tasks += 1
                        if progress_callback:
                            await progress_callback(node.name, DAGStatus.FAILED)

        # 按层执行
        layers = self.get_layers()
        current_parallel = 0

        for layer in layers:
            if self._cancel_event.is_set():
                logger.info("DAG 执行被取消")
                break

            tasks = []
            for node_name in layer:
                node = self.nodes[node_name]
                if node.status == DAGStatus.PENDING:
                    tasks.append(asyncio.create_task(run_node(node)))

            current_parallel = max(current_parallel, len(tasks))
            self.metrics.peak_parallelism = max(
                self.metrics.peak_parallelism, current_parallel
            )

            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        self.metrics.total_duration_ms = (time.time() - start_time) * 1000
        return self.metrics

    def cancel(self):
        """取消执行"""
        self._cancel_event.set()
        for task in self._running_tasks.values():
            task.cancel()

    def get_node(self, name: str) -> Optional[DAGNode]:
        return self.nodes.get(name)

    def get_status_summary(self) -> Dict[str, int]:
        """获取状态统计"""
        summary = defaultdict(int)
        for node in self.nodes.values():
            summary[node.status.value] += 1
        return dict(summary)

    def to_dict(self) -> dict:
        return {
            "nodes": {name: node.to_dict() for name, node in self.nodes.items()},
            "edges": [{"source": e.source, "target": e.target} for e in self.edges],
            "layers": self.get_layers(),
            "metrics": self.metrics.to_dict(),
            "status_summary": self.get_status_summary(),
        }
