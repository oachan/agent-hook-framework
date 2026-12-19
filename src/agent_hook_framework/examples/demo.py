"""Run an async Deep Agents Hook with a local echo model."""

from dataclasses import replace

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import HumanMessage

from ..core import HookDispatcher, ModelResponseContext
from ..integrations.deepagents import create_local_agent


class EchoModel(SimpleChatModel):
    @property
    def _llm_type(self) -> str:
        return "hook-framework-demo"

    def bind_tools(self, tools, **kwargs):
        return self

    def _call(self, messages, stop=None, run_manager=None, **kwargs) -> str:
        return messages[-1].text


class LabelResponse:
    async def after_model(self, context: ModelResponseContext) -> ModelResponseContext:
        if context.response is None:
            return context
        response = context.response
        data = response["data"]
        return replace(context, response={**response, "data": {**data, "content": f"[after_model] {data['content']}"}})


async def run_demo(prompt: str) -> str:
    agent = create_local_agent(EchoModel(), dispatcher=HookDispatcher([LabelResponse()]))
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=prompt)]},
        {"configurable": {"thread_id": "local-demo"}},
    )
    return result["messages"][-1].text
