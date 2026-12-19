"""Convert model refusal responses into structured provider errors."""

from ..core import ModelResponseContext


class _ModelRefusalHook:
    async def after_model(self, context: ModelResponseContext) -> None:
        from langchain_core.exceptions import ModelRefusalError
        from langchain_core.messages import messages_from_dict

        message = None
        if context.response is not None:
            (message,) = messages_from_dict([context.response])
            for block in message.content_blocks:
                if block["type"] == "refusal":
                    raise ModelRefusalError.from_refusal(block, raw_message=message)
        if context.refusal is not None:
            reason = context.refusal.get("reason") or context.refusal.get("provider_refusal")
            if reason:
                raise ModelRefusalError(str(reason), raw_message=message)
            raise ModelRefusalError(raw_message=message)
