"""
CORTEX 上下文总线 — Agent 间通信与数据共享

核心功能:
- 发布/订阅模式的消息传递
- 共享上下文数据存储
- 事件驱动的 Agent 协调
- 数据版本控制与快照
"""

import asyncio
import json
import time
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set
from collections import defaultdict
from copy import deepcopy

logger = logging.getLogger("cortex.context_bus")


class MessageType(Enum):
    """消息类型"""
    DATA = "data"           # 数据传递
    EVENT = "event"         # 事件通知
    REQUEST = "request"     # 请求数据
    RESPONSE = "response"   # 响应数据
    ERROR = "error"         # 错误通知
    HEARTBEAT = "heartbeat" # 心跳检测
    BROADCAST = "broadcast" # 广播消息


@dataclass
class Message:
    """消息定义"""
    msg_type: MessageType
    source: str             # 发送者 Agent 名称
    target: Optional[str]   # 接收者（None = 广播）
    topic: str              # 消息主题
    payload: Any            # 消息负载
    timestamp: float = field(default_factory=time.time)
    message_id: str = ""
    correlation_id: Optional[str] = None  # 关联 ID（用于请求-响应配对）

    def __post_init__(self):
        if not self.message_id:
            self.message_id = f"{self.source}_{self.topic}_{int(self.timestamp * 1000)}"

    def to_dict(self) -> dict:
        return {
            "msg_type": self.msg_type.value,
            "source": self.source,
            "target": self.target,
            "topic": self.topic,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "message_id": self.message_id,
            "correlation_id": self.correlation_id,
        }


@dataclass
class ContextSnapshot:
    """上下文快照 — 用于回滚和审计"""
    snapshot_id: str
    timestamp: float
    data: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


class ContextBus:
    """
    上下文总线 — Agent 间通信中枢

    功能:
    1. 共享上下文: Agent 可读写共享数据空间
    2. 发布/订阅: 基于 topic 的消息路由
    3. 请求/响应: 支持同步风格的异步通信
    4. 快照/回滚: 支持上下文状态保存与恢复
    5. 数据版本: 自动追踪数据变更历史
    """

    def __init__(self):
        # 共享上下文数据
        self._context: Dict[str, Any] = {}
        self._context_versions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        # 发布/订阅
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._async_subscribers: Dict[str, List[Callable]] = defaultdict(list)

        # 消息队列
        self._message_queue: asyncio.Queue = asyncio.Queue()
        self._message_history: List[Message] = []

        # 快照
        self._snapshots: List[ContextSnapshot] = []

        # 事件
        self._data_events: Dict[str, asyncio.Event] = {}

        # 统计
        self._stats = {
            "messages_sent": 0,
            "messages_received": 0,
            "data_writes": 0,
            "data_reads": 0,
            "snapshots_created": 0,
        }

    # === 共享上下文操作 ===

    def set(self, key: str, value: Any, source: str = "system"):
        """设置上下文数据"""
        old_value = self._context.get(key)
        self._context[key] = deepcopy(value)
        self._context_versions[key].append({
            "value": deepcopy(value),
            "source": source,
            "timestamp": time.time(),
            "version": len(self._context_versions[key]) + 1,
        })
        self._stats["data_writes"] += 1

        # 触发等待事件
        if key in self._data_events:
            self._data_events[key].set()

        logger.debug(f"Context SET: {key} (from {source})")

    def get(self, key: str, default: Any = None) -> Any:
        """获取上下文数据"""
        self._stats["data_reads"] += 1
        return deepcopy(self._context.get(key, default))

    def get_all(self) -> Dict[str, Any]:
        """获取完整上下文"""
        return deepcopy(self._context)

    def has(self, key: str) -> bool:
        return key in self._context

    def delete(self, key: str):
        """删除上下文数据"""
        if key in self._context:
            del self._context[key]

    def keys(self) -> Set[str]:
        return set(self._context.keys())

    def get_version_history(self, key: str) -> List[Dict]:
        """获取数据版本历史"""
        return self._context_versions.get(key, [])

    def merge(self, key: str, data: Dict, source: str = "system"):
        """合并数据到已有字典"""
        existing = self._context.get(key, {})
        if isinstance(existing, dict) and isinstance(data, dict):
            existing.update(data)
            self.set(key, existing, source)
        else:
            self.set(key, data, source)

    async def wait_for(self, key: str, timeout: float = 60.0) -> Any:
        """等待某个 key 出现"""
        if self.has(key):
            return self.get(key)
        event = self._data_events.setdefault(key, asyncio.Event())
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            return self.get(key)
        except asyncio.TimeoutError:
            return None

    # === 发布/订阅 ===

    def subscribe(self, topic: str, callback: Callable, async_mode: bool = False):
        """订阅消息主题"""
        if async_mode:
            self._async_subscribers[topic].append(callback)
        else:
            self._subscribers[topic].append(callback)
        logger.debug(f"订阅: {topic} (async={async_mode})")

    def unsubscribe(self, topic: str, callback: Callable):
        """取消订阅"""
        if callback in self._subscribers[topic]:
            self._subscribers[topic].remove(callback)
        if callback in self._async_subscribers[topic]:
            self._async_subscribers[topic].remove(callback)

    async def publish(self, message: Message):
        """发布消息"""
        self._stats["messages_sent"] += 1
        self._message_history.append(message)

        # 同步订阅者
        for callback in self._subscribers.get(message.topic, []):
            try:
                callback(message)
            except Exception as e:
                logger.error(f"订阅者回调错误 ({message.topic}): {e}")

        # 通配符订阅
        for callback in self._subscribers.get("*", []):
            try:
                callback(message)
            except Exception as e:
                logger.error(f"通配符订阅者回调错误: {e}")

        # 异步订阅者
        for callback in self._async_subscribers.get(message.topic, []):
            try:
                await callback(message)
            except Exception as e:
                logger.error(f"异步订阅者回调错误 ({message.topic}): {e}")

        # 放入队列
        await self._message_queue.put(message)

    async def emit(self, source: str, topic: str, payload: Any,
                   msg_type: MessageType = MessageType.DATA):
        """快捷发布"""
        msg = Message(
            msg_type=msg_type,
            source=source,
            target=None,
            topic=topic,
            payload=payload,
        )
        await self.publish(msg)

    async def request(self, source: str, target: str, topic: str,
                      payload: Any, timeout: float = 30.0) -> Optional[Any]:
        """请求-响应模式"""
        correlation_id = f"req_{source}_{target}_{int(time.time() * 1000)}"
        response_event = asyncio.Event()
        response_data = {"value": None}

        async def response_handler(msg: Message):
            if msg.correlation_id == correlation_id:
                response_data["value"] = msg.payload
                response_event.set()

        self.subscribe(f"response_{topic}", response_handler, async_mode=True)

        request_msg = Message(
            msg_type=MessageType.REQUEST,
            source=source,
            target=target,
            topic=topic,
            payload=payload,
            correlation_id=correlation_id,
        )
        await self.publish(request_msg)

        try:
            await asyncio.wait_for(response_event.wait(), timeout=timeout)
            return response_data["value"]
        except asyncio.TimeoutError:
            logger.warning(f"请求超时: {source} -> {target} ({topic})")
            return None
        finally:
            self.unsubscribe(f"response_{topic}", response_handler)

    async def respond(self, source: str, topic: str, payload: Any,
                      correlation_id: str):
        """响应请求"""
        msg = Message(
            msg_type=MessageType.RESPONSE,
            source=source,
            target=None,
            topic=f"response_{topic}",
            payload=payload,
            correlation_id=correlation_id,
        )
        await self.publish(msg)

    # === 快照/回滚 ===

    def create_snapshot(self, metadata: Optional[Dict] = None) -> ContextSnapshot:
        """创建上下文快照"""
        snapshot = ContextSnapshot(
            snapshot_id=f"snap_{int(time.time() * 1000)}",
            timestamp=time.time(),
            data=deepcopy(self._context),
            metadata=metadata or {},
        )
        self._snapshots.append(snapshot)
        self._stats["snapshots_created"] += 1
        logger.info(f"快照创建: {snapshot.snapshot_id}")
        return snapshot

    def restore_snapshot(self, snapshot_id: str) -> bool:
        """从快照恢复"""
        for snapshot in reversed(self._snapshots):
            if snapshot.snapshot_id == snapshot_id:
                self._context = deepcopy(snapshot.data)
                logger.info(f"快照恢复: {snapshot_id}")
                return True
        logger.warning(f"快照未找到: {snapshot_id}")
        return False

    def get_snapshots(self) -> List[Dict]:
        """获取所有快照信息"""
        return [
            {
                "id": s.snapshot_id,
                "timestamp": s.timestamp,
                "keys": list(s.data.keys()),
                "metadata": s.metadata,
            }
            for s in self._snapshots
        ]

    # === 消息历史 ===

    def get_message_history(self, topic: Optional[str] = None,
                           source: Optional[str] = None,
                           limit: int = 100) -> List[Dict]:
        """获取消息历史"""
        messages = self._message_history
        if topic:
            messages = [m for m in messages if m.topic == topic]
        if source:
            messages = [m for m in messages if m.source == source]
        return [m.to_dict() for m in messages[-limit:]]

    def clear_history(self):
        """清空消息历史"""
        self._message_history.clear()

    # === 统计 ===

    def get_stats(self) -> Dict:
        return {
            **self._stats,
            "context_keys": len(self._context),
            "message_history_size": len(self._message_history),
            "snapshot_count": len(self._snapshots),
            "subscriber_topics": len(self._subscribers),
        }

    def reset(self):
        """重置总线"""
        self._context.clear()
        self._context_versions.clear()
        self._message_history.clear()
        self._snapshots.clear()
        self._data_events.clear()
        self._stats = {k: 0 for k in self._stats}
