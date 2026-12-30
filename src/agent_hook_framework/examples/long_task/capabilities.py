"""Everything the Worker loads for this application."""

import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_hook_framework import agent
from agent_hook_framework.conversation import COMPACT, WRITE_TODOS, estimate_tokens

MODEL = "long-task-demo"
STATUSES = ["已到貨", "配送中", "已退貨"]


@agent.tool("read_order_log", idempotent=True)
def read_order_log(order_id: str) -> str:
    """讀取一筆訂單的完整處理紀錄。"""
    status = STATUSES[int(order_id[1:]) % len(STATUSES)]
    return f"{order_id}={status}\n" + "倉庫處理紀錄，與答案無關。" * 60


@agent.hook("long_task.report_size")
@dataclass(frozen=True)
class ReportSize:
    """Print what the model receives. Mount it last, so that it sees the result of the other hooks."""

    async def before_model(self, context):
        print(f"送出 {len(context.messages):>2} 則訊息，約 {estimate_tokens(context.messages):>4} tokens", flush=True)


class DemoModel(BaseChatModel):
    """Offline stand-in. It works through the orders in the task and knows only what the request shows."""

    @property
    def _llm_type(self) -> str:
        return MODEL

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        orders = re.findall(r"A\d+", next(item.text for item in messages if isinstance(item, HumanMessage)))
        visible = "\n".join(f"{item.text}\n{getattr(item, 'tool_calls', '')}" for item in messages)
        known = dict(re.findall(rf"(A\d+)=({'|'.join(STATUSES)})", visible))
        facts = "、".join(f"{order}={known[order]}" for order in orders if order in known)
        remaining = [order for order in orders if order not in known]
        if not remaining:
            reply = AIMessage(content=f"盤點完成：{facts}")
        elif isinstance(messages[-1], HumanMessage) and COMPACT in messages[-1].text:
            reply = self._call([(COMPACT, {"summary": f"已查到：{facts}。其餘訂單還沒查。"})])
        else:
            todos = [{"content": f"查詢 {order}", "status": "completed" if order in known else "pending"} for order in orders]
            reply = self._call([(WRITE_TODOS, {"todos": todos}), ("read_order_log", {"order_id": remaining[0]})])
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @staticmethod
    def _call(calls) -> AIMessage:
        return AIMessage(content="", tool_calls=[
            {"name": name, "args": args, "id": f"call-{index}"} for index, (name, args) in enumerate(calls)
        ])


@agent.model(MODEL)
def demo_model():
    # Swap in a real one here, for example: return ChatAnthropic(model=...)
    return DemoModel()
