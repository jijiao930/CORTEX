"""
CORTEX LLM 客户端 — AI 推理引擎

核心功能:
- 多模型支持 (MiMo / DeepSeek / Claude / Gemini)
- 连接池管理与复用
- 指数退避重试
- Token 计数与预算控制
- 流式响应支持
- 并发请求限制
- 响应缓存
- 结构化输出解析 (JSON / Markdown / 自定义)
"""

import os
import json
import time
import asyncio
import hashlib
import logging
from enum import Enum
from typing import Any, Dict, List, Optional, AsyncIterator, Callable, Tuple
from dataclasses import dataclass, field
from collections import OrderedDict

logger = logging.getLogger("cortex.llm")


class ModelProvider(Enum):
    MIMO = "mimo"
    DEEPSEEK = "deepseek"
    CLAUDE = "claude"
    GEMINI = "gemini"
    OPENAI = "openai"


@dataclass
class LLMMessage:
    """LLM 消息"""
    role: str  # system / user / assistant
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    """LLM 响应"""
    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0
    cached: bool = False
    finish_reason: str = "stop"
    raw_response: Optional[Dict] = None

    @property
    def cost_estimate(self) -> float:
        """估算成本 (USD)"""
        pricing = {
            "mimo": (0.001, 0.002),
            "deepseek": (0.0008, 0.0016),
            "claude": (0.003, 0.015),
            "gemini": (0.0005, 0.0015),
        }
        input_price, output_price = pricing.get(self.provider, (0.001, 0.002))
        return (self.prompt_tokens * input_price + self.completion_tokens * output_price) / 1000

    def to_dict(self) -> dict:
        return {
            "content": self.content[:200] + "..." if len(self.content) > 200 else self.content,
            "model": self.model,
            "provider": self.provider,
            "tokens": self.total_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "cached": self.cached,
        }


@dataclass
class LLMConfig:
    """LLM 配置"""
    provider: ModelProvider = ModelProvider.MIMO
    model: str = "mimo-v2.5-pro"
    api_key: str = ""
    api_base: str = "https://api.xiaomimimo.com/v1"
    max_tokens: int = 4096
    temperature: float = 0.3
    top_p: float = 0.9
    timeout: int = 120
    max_retries: int = 3
    retry_delay: float = 1.0
    max_concurrent: int = 5
    cache_enabled: bool = True
    cache_max_size: int = 1000
    cache_ttl_seconds: int = 3600


class TokenBudget:
    """Token 预算管理器"""

    def __init__(self, daily_limit: int = 100_000_000):
        self.daily_limit = daily_limit
        self._usage: Dict[str, int] = {}  # date -> tokens
        self._agent_usage: Dict[str, int] = {}  # agent -> tokens
        self._session_total = 0

    def can_spend(self, estimated_tokens: int, agent: str = "") -> bool:
        """检查是否在预算内"""
        today = time.strftime("%Y-%m-%d")
        daily_used = self._usage.get(today, 0)
        return daily_used + estimated_tokens <= self.daily_limit

    def record_usage(self, tokens: int, agent: str = ""):
        """记录使用量"""
        today = time.strftime("%Y-%m-%d")
        self._usage[today] = self._usage.get(today, 0) + tokens
        self._agent_usage[agent] = self._agent_usage.get(agent, 0) + tokens
        self._session_total += tokens

    def get_stats(self) -> Dict:
        today = time.strftime("%Y-%m-%d")
        return {
            "daily_used": self._usage.get(today, 0),
            "daily_limit": self.daily_limit,
            "daily_remaining": self.daily_limit - self._usage.get(today, 0),
            "session_total": self._session_total,
            "by_agent": dict(self._agent_usage),
        }


class ResponseCache:
    """响应缓存 — LRU + TTL"""

    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        self._cache: OrderedDict[str, Tuple[LLMResponse, float]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl
        self._hits = 0
        self._misses = 0

    def _make_key(self, messages: List[LLMMessage], model: str, temperature: float) -> str:
        content = json.dumps([m.to_dict() for m in messages], sort_keys=True)
        raw = f"{model}:{temperature}:{content}"
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, messages: List[LLMMessage], model: str, temperature: float) -> Optional[LLMResponse]:
        key = self._make_key(messages, model, temperature)
        if key in self._cache:
            response, ts = self._cache[key]
            if time.time() - ts < self._ttl:
                self._cache.move_to_end(key)
                self._hits += 1
                response.cached = True
                return response
            else:
                del self._cache[key]
        self._misses += 1
        return None

    def put(self, messages: List[LLMMessage], model: str, temperature: float,
            response: LLMResponse):
        key = self._make_key(messages, model, temperature)
        self._cache[key] = (response, time.time())
        if len(self._cache) > self._max_size:
            self._cache.popitem(last=False)

    def get_stats(self) -> Dict:
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{self._hits / max(total, 1):.1%}",
        }

    def clear(self):
        self._cache.clear()


class LLMClient:
    """
    LLM 客户端 — AI 推理引擎

    核心能力:
    1. 多模型 API 调用 (OpenAI 兼容格式)
    2. 连接池复用
    3. 指数退避重试
    4. Token 预算控制
    5. 响应缓存
    6. 并发限制
    7. 结构化输出解析
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.token_budget = TokenBudget()
        self.cache = ResponseCache(
            max_size=self.config.cache_max_size,
            ttl=self.config.cache_ttl_seconds,
        ) if self.config.cache_enabled else None

        self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
        self._session = None  # aiohttp session, lazy init
        self._total_requests = 0
        self._total_tokens = 0
        self._total_latency_ms = 0

    async def _get_session(self):
        """获取或创建 HTTP 会话"""
        if self._session is None or self._session.closed:
            try:
                import aiohttp
                connector = aiohttp.TCPConnector(
                    limit=self.config.max_concurrent,
                    limit_per_host=self.config.max_concurrent,
                    ttl_dns_cache=300,
                )
                timeout = aiohttp.ClientTimeout(total=self.config.timeout)
                self._session = aiohttp.ClientSession(
                    connector=connector,
                    timeout=timeout,
                )
            except ImportError:
                # aiohttp 不可用，使用 httpx 回退
                pass
        return self._session

    async def chat(
        self,
        messages: List[LLMMessage],
        agent_name: str = "",
        response_format: Optional[str] = None,
        stop_sequences: Optional[List[str]] = None,
    ) -> LLMResponse:
        """
        发送聊天请求

        Args:
            messages: 消息列表
            agent_name: 调用者 Agent 名称 (用于 Token 统计)
            response_format: 响应格式 ("json" / None)
            stop_sequences: 停止序列

        Returns:
            LLMResponse
        """
        # 检查缓存
        if self.cache:
            cached = self.cache.get(messages, self.config.model, self.config.temperature)
            if cached:
                logger.debug(f"缓存命中: {agent_name}")
                return cached

        # Token 预算检查
        estimated_tokens = self._estimate_tokens(messages)
        if not self.token_budget.can_spend(estimated_tokens, agent_name):
            raise TokenBudgetExceeded(
                f"Token 预算不足: 需要 {estimated_tokens}, "
                f"剩余 {self.token_budget.get_stats()['daily_remaining']}"
            )

        # 并发控制
        async with self._semaphore:
            response = await self._call_with_retry(
                messages, agent_name, response_format, stop_sequences
            )

        # 记录使用量
        self.token_budget.record_usage(response.total_tokens, agent_name)
        self._total_requests += 1
        self._total_tokens += response.total_tokens
        self._total_latency_ms += response.latency_ms

        # 存入缓存
        if self.cache and not response.cached:
            self.cache.put(messages, self.config.model, self.config.temperature, response)

        return response

    async def _call_with_retry(
        self,
        messages: List[LLMMessage],
        agent_name: str,
        response_format: Optional[str],
        stop_sequences: Optional[List[str]],
    ) -> LLMResponse:
        """带重试的 API 调用"""
        last_error = None

        for attempt in range(self.config.max_retries + 1):
            try:
                start_time = time.time()

                # 构建请求
                request_body = {
                    "model": self.config.model,
                    "messages": [m.to_dict() for m in messages],
                    "max_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                }

                if response_format == "json":
                    request_body["response_format"] = {"type": "json_object"}
                if stop_sequences:
                    request_body["stop"] = stop_sequences

                # 发送请求
                response_data = await self._send_request(request_body)

                latency_ms = (time.time() - start_time) * 1000

                # 解析响应
                content = response_data.get("choices", [{}])[0].get("message", {}).get("content", "")
                usage = response_data.get("usage", {})

                return LLMResponse(
                    content=content,
                    model=self.config.model,
                    provider=self.config.provider.value,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                    latency_ms=latency_ms,
                    finish_reason=response_data.get("choices", [{}])[0].get("finish_reason", "stop"),
                    raw_response=response_data,
                )

            except Exception as e:
                last_error = e
                if attempt < self.config.max_retries:
                    delay = self.config.retry_delay * (2 ** attempt)
                    logger.warning(
                        f"LLM 调用失败 (尝试 {attempt + 1}): {e}, "
                        f"{delay:.1f}s 后重试"
                    )
                    await asyncio.sleep(delay)

        raise LLMCallError(f"LLM 调用失败 (重试 {self.config.max_retries} 次): {last_error}")

    async def _send_request(self, body: Dict) -> Dict:
        """发送 HTTP 请求"""
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.config.api_base}/chat/completions"

        session = await self._get_session()
        if session:
            async with session.post(url, json=body, headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise LLMCallError(f"API 错误 {resp.status}: {text[:500]}")
                return await resp.json()
        else:
            # httpx 回退
            import httpx
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                resp = await client.post(url, json=body, headers=headers)
                resp.raise_for_status()
                return resp.json()

    async def chat_with_json(
        self,
        messages: List[LLMMessage],
        agent_name: str = "",
        schema: Optional[Dict] = None,
    ) -> Dict:
        """发送请求并解析 JSON 响应"""
        # 在 system prompt 中添加 JSON 格式要求
        json_instruction = LLMMessage(
            role="system",
            content="请以 JSON 格式回复。确保输出是有效的 JSON。"
        )
        full_messages = [json_instruction] + messages

        response = await self.chat(
            full_messages,
            agent_name=agent_name,
            response_format="json",
        )

        # 解析 JSON
        try:
            # 尝试直接解析
            return json.loads(response.content)
        except json.JSONDecodeError:
            # 尝试从 markdown 代码块中提取
            import re
            json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response.content, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
            # 尝试找到第一个 { 或 [
            for i, c in enumerate(response.content):
                if c in "{[":
                    try:
                        return json.loads(response.content[i:])
                    except json.JSONDecodeError:
                        continue
            raise ValueError(f"无法解析 JSON 响应: {response.content[:200]}")

    async def chat_stream(
        self,
        messages: List[LLMMessage],
        agent_name: str = "",
    ) -> AsyncIterator[str]:
        """流式聊天"""
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.config.model,
            "messages": [m.to_dict() for m in messages],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "stream": True,
        }

        session = await self._get_session()
        url = f"{self.config.api_base}/chat/completions"

        async with session.post(url, json=body, headers=headers) as resp:
            async for line in resp.content:
                line = line.decode("utf-8").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    try:
                        data = json.loads(line[6:])
                        delta = data.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue

    def _estimate_tokens(self, messages: List[LLMMessage]) -> int:
        """估算 Token 数"""
        total_chars = sum(len(m.content) for m in messages)
        # 中文约 1.5 字/token，英文约 4 字符/token
        return int(total_chars / 2) + 100  # 100 buffer

    def _estimate_response_tokens(self, messages: List[LLMMessage]) -> int:
        """估算响应 Token 数"""
        return min(self.config.max_tokens, 1000)

    def get_stats(self) -> Dict:
        return {
            "total_requests": self._total_requests,
            "total_tokens": self._total_tokens,
            "avg_latency_ms": round(
                self._total_latency_ms / max(self._total_requests, 1), 1
            ),
            "token_budget": self.token_budget.get_stats(),
            "cache": self.cache.get_stats() if self.cache else "disabled",
        }

    async def close(self):
        """关闭连接"""
        if self._session and not self._session.closed:
            await self._session.close()


class TokenBudgetExceeded(Exception):
    pass


class LLMCallError(Exception):
    pass
