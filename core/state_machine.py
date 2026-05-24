"""
CORTEX 状态机 — 流水线状态管理与转换

管理整个文档分析流水线的生命周期状态。
"""

import time
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any

logger = logging.getLogger("cortex.state")


class PipelineState(Enum):
    """流水线状态"""
    IDLE = "idle"                    # 空闲
    INITIALIZING = "initializing"    # 初始化中
    INGESTING = "ingesting"          # 文档摄入中
    PROCESSING = "processing"        # 处理中（OCR/解析/NLU）
    EXTRACTING = "extracting"        # 实体/关系提取中
    BUILDING_KG = "building_kg"      # 知识图谱构建中
    ANALYZING = "analyzing"          # 洞察分析中
    GENERATING = "generating"        # 报告生成中
    VALIDATING = "validating"        # 验证中
    COMPLETED = "completed"          # 完成
    FAILED = "failed"                # 失败
    CANCELLED = "cancelled"          # 已取消
    PAUSED = "paused"                # 暂停


# 状态转换规则
VALID_TRANSITIONS: Dict[PipelineState, List[PipelineState]] = {
    PipelineState.IDLE: [PipelineState.INITIALIZING, PipelineState.CANCELLED],
    PipelineState.INITIALIZING: [
        PipelineState.INGESTING, PipelineState.FAILED, PipelineState.CANCELLED
    ],
    PipelineState.INGESTING: [
        PipelineState.PROCESSING, PipelineState.FAILED, PipelineState.CANCELLED
    ],
    PipelineState.PROCESSING: [
        PipelineState.EXTRACTING, PipelineState.FAILED, PipelineState.CANCELLED,
        PipelineState.PAUSED
    ],
    PipelineState.EXTRACTING: [
        PipelineState.BUILDING_KG, PipelineState.FAILED, PipelineState.CANCELLED
    ],
    PipelineState.BUILDING_KG: [
        PipelineState.ANALYZING, PipelineState.FAILED, PipelineState.CANCELLED
    ],
    PipelineState.ANALYZING: [
        PipelineState.GENERATING, PipelineState.VALIDATING,
        PipelineState.FAILED, PipelineState.CANCELLED
    ],
    PipelineState.VALIDATING: [
        PipelineState.GENERATING, PipelineState.FAILED, PipelineState.CANCELLED
    ],
    PipelineState.GENERATING: [
        PipelineState.COMPLETED, PipelineState.FAILED, PipelineState.CANCELLED
    ],
    PipelineState.COMPLETED: [PipelineState.IDLE],
    PipelineState.FAILED: [PipelineState.IDLE, PipelineState.INITIALIZING],
    PipelineState.CANCELLED: [PipelineState.IDLE],
    PipelineState.PAUSED: [PipelineState.PROCESSING, PipelineState.CANCELLED],
}


@dataclass
class StateTransition:
    """状态转换记录"""
    from_state: PipelineState
    to_state: PipelineState
    timestamp: float
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineContext:
    """流水线上下文"""
    pipeline_id: str
    document_path: str = ""
    document_type: str = ""
    batch_mode: bool = False
    batch_paths: List[str] = field(default_factory=list)
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        elif self.start_time:
            return time.time() - self.start_time
        return None


class StateMachine:
    """
    流水线状态机

    职责:
    - 管理状态转换合法性
    - 记录状态历史
    - 触发状态回调
    - 提供状态查询接口
    """

    def __init__(self, pipeline_id: str):
        self.pipeline_id = pipeline_id
        self._state = PipelineState.IDLE
        self._history: List[StateTransition] = []
        self._callbacks: Dict[PipelineState, List[Callable]] = {}
        self._context = PipelineContext(pipeline_id=pipeline_id)
        self._state_enter_time = time.time()

    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def context(self) -> PipelineContext:
        return self._context

    @property
    def history(self) -> List[StateTransition]:
        return list(self._history)

    @property
    def is_terminal(self) -> bool:
        return self._state in (
            PipelineState.COMPLETED,
            PipelineState.FAILED,
            PipelineState.CANCELLED,
        )

    @property
    def is_running(self) -> bool:
        return self._state not in (
            PipelineState.IDLE,
            PipelineState.COMPLETED,
            PipelineState.FAILED,
            PipelineState.CANCELLED,
            PipelineState.PAUSED,
        )

    @property
    def state_duration(self) -> float:
        return time.time() - self._state_enter_time

    def transition(self, to_state: PipelineState, reason: str = "",
                   metadata: Optional[Dict] = None) -> bool:
        """
        尝试状态转换

        Args:
            to_state: 目标状态
            reason: 转换原因
            metadata: 附加元数据

        Returns:
            是否转换成功
        """
        valid_targets = VALID_TRANSITIONS.get(self._state, [])
        if to_state not in valid_targets:
            logger.warning(
                f"非法状态转换: {self._state.value} -> {to_state.value} "
                f"(允许: {[s.value for s in valid_targets]})"
            )
            return False

        transition = StateTransition(
            from_state=self._state,
            to_state=to_state,
            timestamp=time.time(),
            reason=reason,
            metadata=metadata or {},
        )
        self._history.append(transition)

        old_state = self._state
        self._state = to_state
        self._state_enter_time = time.time()

        # 更新上下文
        if to_state == PipelineState.INITIALIZING:
            self._context.start_time = time.time()
        elif to_state in (PipelineState.COMPLETED, PipelineState.FAILED,
                          PipelineState.CANCELLED):
            self._context.end_time = time.time()
        if to_state == PipelineState.FAILED:
            self._context.error_message = reason

        logger.info(
            f"[{self.pipeline_id}] {old_state.value} -> {to_state.value}"
            + (f" ({reason})" if reason else "")
        )

        # 触发回调
        for callback in self._callbacks.get(to_state, []):
            try:
                callback(self._context, transition)
            except Exception as e:
                logger.error(f"状态回调错误 ({to_state.value}): {e}")

        return True

    def on_enter(self, state: PipelineState, callback: Callable):
        """注册状态进入回调"""
        self._callbacks.setdefault(state, []).append(callback)

    def force_state(self, state: PipelineState, reason: str = "forced"):
        """强制设置状态（仅用于恢复）"""
        self._state = state
        self._state_enter_time = time.time()
        self._history.append(StateTransition(
            from_state=self._state,
            to_state=state,
            timestamp=time.time(),
            reason=reason,
            metadata={"forced": True},
        ))

    def get_progress(self) -> Dict[str, Any]:
        """获取进度信息"""
        state_order = [
            PipelineState.IDLE, PipelineState.INITIALIZING,
            PipelineState.INGESTING, PipelineState.PROCESSING,
            PipelineState.EXTRACTING, PipelineState.BUILDING_KG,
            PipelineState.ANALYZING, PipelineState.VALIDATING,
            PipelineState.GENERATING, PipelineState.COMPLETED,
        ]
        try:
            current_idx = state_order.index(self._state)
            progress_pct = (current_idx / (len(state_order) - 1)) * 100
        except ValueError:
            progress_pct = 0

        return {
            "pipeline_id": self.pipeline_id,
            "state": self._state.value,
            "progress_pct": round(progress_pct, 1),
            "duration_seconds": self._context.duration_seconds,
            "is_running": self.is_running,
            "is_terminal": self.is_terminal,
            "state_duration_seconds": round(self.state_duration, 1),
            "history_length": len(self._history),
            "document_path": self._context.document_path,
            "error": self._context.error_message,
        }

    def get_history_summary(self) -> List[Dict]:
        """获取历史摘要"""
        return [
            {
                "from": t.from_state.value,
                "to": t.to_state.value,
                "reason": t.reason,
                "timestamp": t.timestamp,
            }
            for t in self._history
        ]
