"""
CORTEX 核心模块测试

测试 DAG 引擎、上下文总线、状态机
"""

import asyncio
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.dag_engine import DAGEngine, DAGNode, DAGStatus
from core.context_bus import ContextBus, Message, MessageType
from core.state_machine import StateMachine, PipelineState


# === DAG Engine Tests ===

class TestDAGEngine:
    """DAG 引擎测试"""

    def test_create_dag(self):
        """创建 DAG"""
        dag = DAGEngine(max_parallel=4)
        dag.add_node(DAGNode(name="A", agent_name="AgentA"))
        dag.add_node(DAGNode(name="B", agent_name="AgentB", dependencies=["A"]))
        assert len(dag.nodes) == 2

    def test_topology_sort(self):
        """拓扑排序"""
        dag = DAGEngine()
        dag.add_node(DAGNode(name="A", agent_name="AgentA"))
        dag.add_node(DAGNode(name="B", agent_name="AgentB", dependencies=["A"]))
        dag.add_node(DAGNode(name="C", agent_name="AgentC", dependencies=["A"]))
        dag.add_node(DAGNode(name="D", agent_name="AgentD", dependencies=["B", "C"]))

        layers = dag.get_layers()
        assert len(layers) == 3
        assert layers[0] == ["A"]
        assert set(layers[1]) == {"B", "C"}
        assert layers[2] == ["D"]

    def test_no_cycle(self):
        """无环验证"""
        dag = DAGEngine()
        dag.add_node(DAGNode(name="A", agent_name="AgentA"))
        dag.add_node(DAGNode(name="B", agent_name="AgentB", dependencies=["A"]))
        assert dag.validate() == []

    def test_cycle_detection(self):
        """环检测"""
        dag = DAGEngine()
        dag.add_node(DAGNode(name="A", agent_name="AgentA", dependencies=["C"]))
        dag.add_node(DAGNode(name="B", agent_name="AgentB", dependencies=["A"]))
        dag.add_node(DAGNode(name="C", agent_name="AgentC", dependencies=["B"]))
        dag.add_edge("A", "B")
        dag.add_edge("B", "C")
        dag.add_edge("C", "A")
        assert len(dag.validate()) > 0

    def test_ready_nodes(self):
        """就绪节点检测"""
        dag = DAGEngine()
        dag.add_node(DAGNode(name="A", agent_name="AgentA"))
        dag.add_node(DAGNode(name="B", agent_name="AgentB", dependencies=["A"]))

        ready = dag.get_ready_nodes()
        assert len(ready) == 1
        assert ready[0].name == "A"

    def test_build_from_layers(self):
        """从层级构建 DAG"""
        layers = [
            [DAGNode(name="L0A", agent_name="A")],
            [DAGNode(name="L1A", agent_name="B"), DAGNode(name="L1B", agent_name="C")],
            [DAGNode(name="L2A", agent_name="D")],
        ]
        dag = DAGEngine()
        dag.build_from_layers(layers)
        assert len(dag.nodes) == 4
        assert dag.nodes["L1A"].dependencies == ["L0A"]

    @pytest.mark.asyncio
    async def test_execute(self):
        """执行 DAG"""
        dag = DAGEngine(max_parallel=2)
        dag.add_node(DAGNode(name="A", agent_name="AgentA"))
        dag.add_node(DAGNode(name="B", agent_name="AgentB", dependencies=["A"]))
        dag.add_node(DAGNode(name="C", agent_name="AgentC", dependencies=["A"]))

        results = {}

        async def task_fn(node: DAGNode):
            await asyncio.sleep(0.01)
            results[node.name] = True
            return True

        metrics = await dag.execute(task_fn)
        assert metrics.completed_tasks == 3
        assert metrics.failed_tasks == 0
        assert results == {"A": True, "B": True, "C": True}

    @pytest.mark.asyncio
    async def test_execute_with_failure(self):
        """执行失败测试"""
        dag = DAGEngine()
        dag.add_node(DAGNode(name="A", agent_name="AgentA", max_retries=0))
        dag.add_node(DAGNode(name="B", agent_name="AgentB", dependencies=["A"]))

        async def task_fn(node: DAGNode):
            if node.name == "A":
                raise ValueError("测试错误")
            return True

        metrics = await dag.execute(task_fn)
        assert metrics.failed_tasks == 1

    def test_metrics(self):
        """指标测试"""
        dag = DAGEngine()
        dag.add_node(DAGNode(name="A", agent_name="AgentA"))
        dag.add_node(DAGNode(name="B", agent_name="AgentB"))

        assert dag.metrics.total_tasks == 2
        assert dag.metrics.success_rate == 0.0

    def test_to_dict(self):
        """序列化测试"""
        dag = DAGEngine()
        dag.add_node(DAGNode(name="A", agent_name="AgentA"))
        d = dag.to_dict()
        assert "nodes" in d
        assert "layers" in d


# === ContextBus Tests ===

class TestContextBus:
    """上下文总线测试"""

    def test_set_get(self):
        """基本读写"""
        bus = ContextBus()
        bus.set("key1", "value1", source="test")
        assert bus.get("key1") == "value1"

    def test_default_value(self):
        """默认值"""
        bus = ContextBus()
        assert bus.get("nonexistent", "default") == "default"

    def test_has(self):
        """存在检查"""
        bus = ContextBus()
        assert not bus.has("key")
        bus.set("key", "value")
        assert bus.has("key")

    def test_delete(self):
        """删除"""
        bus = ContextBus()
        bus.set("key", "value")
        bus.delete("key")
        assert not bus.has("key")

    def test_merge(self):
        """合并字典"""
        bus = ContextBus()
        bus.set("data", {"a": 1})
        bus.merge("data", {"b": 2})
        assert bus.get("data") == {"a": 1, "b": 2}

    def test_snapshot(self):
        """快照"""
        bus = ContextBus()
        bus.set("key", "v1")
        snap = bus.create_snapshot()
        bus.set("key", "v2")
        assert bus.get("key") == "v2"
        bus.restore_snapshot(snap.snapshot_id)
        assert bus.get("key") == "v1"

    def test_version_history(self):
        """版本历史"""
        bus = ContextBus()
        bus.set("key", "v1")
        bus.set("key", "v2")
        history = bus.get_version_history("key")
        assert len(history) == 2

    def test_stats(self):
        """统计"""
        bus = ContextBus()
        bus.set("a", 1)
        bus.get("a")
        stats = bus.get_stats()
        assert stats["data_writes"] == 1
        assert stats["data_reads"] == 1

    @pytest.mark.asyncio
    async def test_publish_subscribe(self):
        """发布/订阅"""
        bus = ContextBus()
        received = []

        def handler(msg: Message):
            received.append(msg)

        bus.subscribe("test_topic", handler)
        await bus.emit(source="test", topic="test_topic", payload="data")

        assert len(received) == 1
        assert received[0].payload == "data"

    @pytest.mark.asyncio
    async def test_wait_for(self):
        """等待数据"""
        bus = ContextBus()

        async def setter():
            await asyncio.sleep(0.05)
            bus.set("key", "value")

        asyncio.create_task(setter())
        result = await bus.wait_for("key", timeout=1.0)
        assert result == "value"


# === StateMachine Tests ===

class TestStateMachine:
    """状态机测试"""

    def test_initial_state(self):
        """初始状态"""
        sm = StateMachine("test")
        assert sm.state == PipelineState.IDLE

    def test_valid_transition(self):
        """合法转换"""
        sm = StateMachine("test")
        assert sm.transition(PipelineState.INITIALIZING)
        assert sm.state == PipelineState.INITIALIZING

    def test_invalid_transition(self):
        """非法转换"""
        sm = StateMachine("test")
        assert not sm.transition(PipelineState.COMPLETED)
        assert sm.state == PipelineState.IDLE

    def test_full_lifecycle(self):
        """完整生命周期"""
        sm = StateMachine("test")
        sm.transition(PipelineState.INITIALIZING)
        sm.transition(PipelineState.INGESTING)
        sm.transition(PipelineState.PROCESSING)
        sm.transition(PipelineState.EXTRACTING)
        sm.transition(PipelineState.BUILDING_KG)
        sm.transition(PipelineState.ANALYZING)
        sm.transition(PipelineState.GENERATING)
        sm.transition(PipelineState.COMPLETED)
        assert sm.state == PipelineState.COMPLETED
        assert sm.is_terminal

    def test_failure_transition(self):
        """失败转换"""
        sm = StateMachine("test")
        sm.transition(PipelineState.INITIALIZING)
        sm.transition(PipelineState.FAILED, "错误")
        assert sm.state == PipelineState.FAILED
        assert sm.context.error_message == "错误"

    def test_progress(self):
        """进度计算"""
        sm = StateMachine("test")
        sm.transition(PipelineState.INITIALIZING)
        progress = sm.get_progress()
        assert progress["progress_pct"] > 0

    def test_history(self):
        """历史记录"""
        sm = StateMachine("test")
        sm.transition(PipelineState.INITIALIZING, "原因1")
        sm.transition(PipelineState.INGESTING, "原因2")
        assert len(sm.history) == 2

    def test_is_running(self):
        """运行状态"""
        sm = StateMachine("test")
        assert not sm.is_running
        sm.transition(PipelineState.INITIALIZING)
        assert sm.is_running

    def test_callback(self):
        """回调测试"""
        sm = StateMachine("test")
        called = []

        def on_init(ctx, transition):
            called.append(True)

        sm.on_enter(PipelineState.INITIALIZING, on_init)
        sm.transition(PipelineState.INITIALIZING)
        assert len(called) == 1


# === Run Tests ===

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
