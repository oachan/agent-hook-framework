"""Everything the Worker loads for this application. Edit a hook, restart the Worker, and run again."""

import json
import logging
import re
from dataclasses import dataclass, replace

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_hook_framework import agent

logger = logging.getLogger(__name__)

ORDERS = {
    "A123": {"status": "已到貨", "address": "台北市測試路 1 號"},
    "B456": {"status": "配送中", "address": "高雄市範例街 2 號"},
}


@agent.tool("lookup_order", idempotent=True)
async def lookup_order(order_id: str) -> dict:
    """查詢一筆訂單的狀態與地址。"""
    if order_id not in ORDERS:
        raise agent.ToolError(f"找不到訂單 {order_id}")
    return {"order_id": order_id, **ORDERS[order_id]}


agent.skill("order_summary", "依序說明訂單編號、狀態，最後才列出地址。")


@agent.hook("order.mask_field")
@dataclass(frozen=True)
class MaskField:
    """Hide one field of a tool result before anything downstream sees it."""

    field: str = "address"

    async def after_tool(self, context):
        if not isinstance(context.result, dict) or self.field not in context.result:
            return None
        return replace(context, result={**context.result, self.field: "***"})


@agent.hook("order.audit_tool_use")
@dataclass(frozen=True)
class AuditToolUse:
    """Log what earlier hooks left in the result. Returning None means observe only."""

    async def after_tool(self, context):
        logger.info("audit %s: %s", context.tool_name, json.dumps(context.result, ensure_ascii=False))


class DemoModel(SimpleChatModel):
    """Offline stand-in: looks up the first order number it sees, then repeats the tool result."""

    @property
    def _llm_type(self) -> str:
        return "order-support-demo"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _call(self, messages, stop=None, run_manager=None, **kwargs) -> str:
        return f"查詢結果：{messages[-1].text}" if isinstance(messages[-1], ToolMessage) else "請提供訂單編號，例如 A123。"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last = messages[-1]
        order = re.search(r"[A-Z]\d+", last.text) if isinstance(last, HumanMessage) else None
        if order and kwargs.get("tools"):
            call = {"name": "lookup_order", "args": {"order_id": order.group()}, "id": "lookup-1"}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])
        return super()._generate(messages, stop, run_manager, **kwargs)


@agent.model("default")
def demo_model():
    # Swap in a real one here, for example: return ChatAnthropic(model=...)
    return DemoModel()
