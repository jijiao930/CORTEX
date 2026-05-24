"""
CORTEX Agent 基类 — LLM 增强版

所有 Agent 继承此类，自动获得:
- LLM 调用能力 (chat / chat_json)
- 提示词模板管理
- Token 使用统计
- 结构化输出解析
- 错误处理与降级
"""

import time
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cortex.agent")


@dataclass
class AgentResult:
    """Agent 执行结果"""
    agent_name: str
    success: bool
    data: Any = None
    error: Optional[str] = None
    duration_ms: float = 0
    token_usage: int = 0
    llm_calls: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "agent": self.agent_name,
            "success": self.success,
            "duration_ms": round(self.duration_ms, 1),
            "token_usage": self.token_usage,
            "llm_calls": self.llm_calls,
            "confidence": round(self.confidence, 3),
            "error": self.error,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }


class BaseAgent(ABC):
    """
    Agent 基类 (LLM 增强版)

    每个 Agent 自动拥有:
    1. LLM 调用: self.llm_chat() / self.llm_chat_json()
    2. 提示词: self.render_prompt(template_name, **vars)
    3. 统计: self._token_used / self._llm_calls
    4. 降级: self._fallback_enabled / self._use_rules()

    子类只需实现 execute()。
    """

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.logger = logging.getLogger(f"cortex.agent.{name}")

        # LLM 相关
        self._llm_client = None
        self._prompt_manager = None
        self._token_used = 0
        self._llm_calls = 0
        self._fallback_enabled = True  # LLM 失败时降级到规则

        # 统计
        self._execution_count = 0
        self._total_duration_ms = 0
        self._errors = 0

    @abstractmethod
    async def execute(self, context_bus: Any, config: Any) -> Any:
        """执行 Agent 核心逻辑"""
        pass

    async def prepare(self, context_bus: Any, config: Any) -> bool:
        """准备阶段"""
        return True

    async def cleanup(self):
        """清理"""
        pass

    async def run(self, context_bus: Any, config: Any) -> AgentResult:
        """完整执行流程"""
        result = AgentResult(agent_name=self.name, success=False)
        start_time = time.time()

        try:
            # 初始化 LLM
            self._init_llm(config)

            # 准备
            ready = await self.prepare(context_bus, config)
            if not ready:
                result.error = "Agent 准备阶段失败"
                return result

            # 执行
            output = await self.execute(context_bus, config)
            result.data = output
            result.success = True
            result.token_usage = self._token_used
            result.llm_calls = self._llm_calls

            self._execution_count += 1

        except Exception as e:
            self.logger.error(f"Agent {self.name} 执行失败: {e}", exc_info=True)
            result.error = str(e)
            self._errors += 1

        finally:
            result.duration_ms = (time.time() - start_time) * 1000
            self._total_duration_ms += result.duration_ms
            await self.cleanup()

        return result

    def _init_llm(self, config: Any):
        """初始化 LLM 客户端"""
        if self._llm_client is not None:
            return

        try:
            from core.llm_client import LLMClient, LLMConfig
            from core.prompt_manager import PromptManager

            # 从配置创建 LLM 客户端
            llm_config = LLMConfig(
                api_key=getattr(config.model, 'api_key', ''),
                api_base=getattr(config.model, 'api_base', 'https://api.xiaomimimo.com/v1'),
                model=getattr(config.model, 'model_name', 'mimo-v2.5-pro'),
                max_tokens=getattr(config.model, 'max_tokens', 4096),
                temperature=getattr(config.model, 'temperature', 0.3),
            )
            self._llm_client = LLMClient(llm_config)
            self._prompt_manager = PromptManager()

        except Exception as e:
            self.logger.warning(f"LLM 初始化失败，将使用规则引擎: {e}")
            self._llm_client = None

    async def llm_chat(self, messages: List[Dict[str, str]],
                       agent_name: Optional[str] = None) -> str:
        """
        调用 LLM 聊天

        Args:
            messages: [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
            agent_name: 调用者名称 (用于统计)

        Returns:
            LLM 响应文本
        """
        if not self._llm_client:
            raise LLMNotAvailable("LLM 客户端未初始化")

        from core.llm_client import LLMMessage
        llm_messages = [LLMMessage(role=m["role"], content=m["content"]) for m in messages]

        response = await self._llm_client.chat(
            llm_messages,
            agent_name=agent_name or self.name,
        )

        self._token_used += response.total_tokens
        self._llm_calls += 1

        return response.content

    async def llm_chat_json(self, messages: List[Dict[str, str]],
                            agent_name: Optional[str] = None) -> Dict:
        """调用 LLM 并解析 JSON 响应"""
        if not self._llm_client:
            raise LLMNotAvailable("LLM 客户端未初始化")

        from core.llm_client import LLMMessage
        llm_messages = [LLMMessage(role=m["role"], content=m["content"]) for m in messages]

        result = await self._llm_client.chat_with_json(
            llm_messages,
            agent_name=agent_name or self.name,
        )

        self._llm_calls += 1
        return result

    def render_prompt(self, template_name: str, **kwargs) -> str:
        """渲染提示词模板"""
        if not self._prompt_manager:
            raise LLMNotAvailable("提示词管理器未初始化")
        return self._prompt_manager.render(template_name, **kwargs)

    def _use_rules(self, rule_fn, *args, **kwargs) -> Any:
        """降级到规则引擎"""
        if self._fallback_enabled:
            self.logger.info(f"{self.name}: LLM 不可用，降级到规则引擎")
            return rule_fn(*args, **kwargs)
        raise LLMNotAvailable("LLM 不可用且未启用降级")

    def _estimate_tokens(self, text: str) -> int:
        """粗略估算 Token 数"""
        chinese_chars = sum(1 for c in text if ord(c) > 127)
        other_chars = len(text) - chinese_chars
        return int(chinese_chars / 1.5 + other_chars / 4)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "execution_count": self._execution_count,
            "errors": self._errors,
            "total_tokens": self._token_used,
            "llm_calls": self._llm_calls,
            "total_duration_ms": round(self._total_duration_ms, 1),
            "avg_duration_ms": round(
                self._total_duration_ms / max(self._execution_count, 1), 1
            ),
            "success_rate": f"{(self._execution_count - self._errors) / max(self._execution_count, 1):.1%}",
        }


class LLMNotAvailable(Exception):
    """LLM 不可用"""
    pass
