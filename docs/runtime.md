# 用 agent.profile() 執行 Agent（MVP）

開發者用 `agent.profile()` 組合 Hook、Tool 與 skill，再用 `run()` 執行。SDK 負責 Temporal 上的 Agent 迴圈，原文存在 PostgreSQL。

## 五分鐘試跑

需要 Docker 與 [uv](https://docs.astral.sh/uv/)，在專案根目錄執行。示範模型可離線使用，不需要 API key。

```sh
docker compose up -d
uv sync --locked --extra runtime
set -a; . ./dev.env; set +a
uv run --no-sync python -m agent_hook_framework.worker --app agent_hook_framework.examples.order_support.capabilities
```

看到 `Agent Worker ready` 後，開另一個終端機：

```sh
set -a; . ./dev.env; set +a
uv run --no-sync python -m agent_hook_framework.examples.order_support.run --show-messages
uv run --no-sync python -m agent_hook_framework.examples.order_support.run --show-messages --no-hooks
```

第一次的地址是 `***`，第二次是原始地址。Worker 的終端機會印出稽核紀錄。執行過程可在 <http://127.0.0.1:8233> 查看，裡面只有識別與控制資訊，沒有對話內容。

試完用 `docker compose down -v` 移除服務與資料。

## 寫自己的 Hook 與 Tool

最快的方式是修改 [`capabilities.py`](../src/agent_hook_framework/examples/order_support/capabilities.py)，重新啟動 Worker 後再執行一次。用在自己的專案時，把定義放在可匯入的模組，並用 `--app` 指定。

```python
from dataclasses import dataclass, replace
from agent_hook_framework import agent


@agent.hook("order.mask_field", version=1)
@dataclass(frozen=True)
class MaskField:
    field: str = "address"

    async def after_tool(self, context):
        if not isinstance(context.result, dict) or self.field not in context.result:
            return None  # 只觀察，不修改
        return replace(context, result={**context.result, self.field: "***"})


@agent.tool("lookup_order", idempotent=True)
async def lookup_order(order_id: str) -> dict:
    """查詢一筆訂單。"""  # 模型依這段文字判斷何時使用
    ...


@agent.tool("read_document", idempotent=True)
@dataclass(frozen=True)
class ReadDocument:
    allowed: list[str]  # 每個 profile 各有自己的設定

    async def __call__(self, name: str) -> str:
        """讀取一份文件。"""
        if name not in self.allowed:
            raise agent.ToolError(f"{name} 不在允許清單內")
        ...


@agent.model("default")
def build_model():
    return ChatAnthropic(model="...")  # 任何 LangChain chat model
```

```python
assistant = agent.profile(
    system_prompt="只根據查詢結果回答。",
    tools=[lookup_order, ReadDocument(allowed=["faq"])],
    hooks=[MaskField("phone")],
)
result = await assistant.run("訂單 A123 到貨了嗎？")
result.text      # 答案
result.messages  # 完整對話紀錄
```

- Hook 依清單順序執行。可用的掛點是 `before_model`、`after_model`、`before_tool`、`after_tool`。
- 設定只能是文字、數字、布林、`None`、list，以及以文字為鍵的 dict。設定會存進 PostgreSQL，不要放金鑰。
- Hook 的行為改變時增加 `version`。
- `idempotent=True` 表示重複執行沒有害處，失敗時最多嘗試三次。沒有標示的 Tool 只執行一次。
- 會阻塞的 Tool 請寫成一般函式 `def`。`async def` 內阻塞超過 20 秒，會被當成 Worker 中斷。
- `result.messages` 是保存的對話，不含 `before_model` 對當次請求的修改。

## 執行環境設定

| 環境變數 | 用途 | 沒設定時 |
| --- | --- | --- |
| `TEMPORAL_ADDRESS` | Temporal 位址 | 報錯 |
| `TEMPORAL_NAMESPACE`、`TEMPORAL_API_KEY`、`TEMPORAL_TLS_*` | [Temporal 官方設定](https://docs.temporal.io/references/client-environment-configuration) | Temporal 預設值 |
| `AGENT_HOOK_QUEUE` | 對應裝有這個應用模組的 Worker | 報錯 |
| `AGENT_HOOK_STORE` | PostgreSQL 位址 | 報錯 |
| `AGENT_HOOK_START_TIMEOUT` | 等待 Worker 接手的秒數 | 10 |

應用端與 Worker 使用同一組設定。同一個 queue 的 Worker 要載入相同的模組。資料表由 Worker 首次啟動時建立。

## 錯誤

所有錯誤都繼承 `agent.AgentError`。任務建立後的錯誤帶有 `run_id`。

| 錯誤 | 意思 |
| --- | --- |
| `ProfileError` | Hook、Tool 或參數不合格，訊息指出位置 |
| `RuntimeNotConfigured` | 缺少或填錯環境變數 |
| `RuntimeUnavailable` | 連不上服務，或沒有 Worker 接手；沒有執行任何步驟 |
| `CapabilityUnavailable` | Worker 沒有載入 profile 用到的能力 |
| `HookFailed` | Hook 拋錯，`hook` 與 `point` 指出是哪一個、在哪個掛點 |
| `ModelFailed`、`ToolFailed` | 重試後仍失敗，或結果無法使用 |
| `TurnLimitExceeded` | 用完 `max_turns` 仍要求 Tool |
| `RunOutcomeUnknown` | 無法確認 Tool 或任務是否完成，重試前請先查證 |

模型要求沒有掛載的 Tool、參數不符，或 Tool 拋出 `agent.ToolError` 時，錯誤會以同一個 call ID 回給模型，任務繼續。

## 運作方式

1. `profile()` 檢查並固定定義。Hook 與 Tool 只留下名稱、版本與設定，不傳送程式碼。
2. `run()` 先把定義與輸入寫入 PostgreSQL，再啟動 Temporal Workflow。Temporal 只收到任務 ID、輪次、呼叫序號與可否重試。
3. 每輪由 Worker 依設定重建 Hook 與 Tool，再執行一次模型步驟，以及零到多次 Tool 步驟。每個步驟的結果各自寫入 PostgreSQL。
4. 模型不再要求 Tool 時，`run()` 從 PostgreSQL 讀回答案。

Worker 中斷時，已記錄的 Tool 不會重跑，未完成的模型步驟約 20 秒後由其他 Worker 接手。

## 目前限制

- 同一輪的 Tool 依序執行。
- 不支援附件、串流、跨任務對話與模型的 `thinking_level`。
- 有副作用的 Tool 沒有去重。執行途中中斷時會回報 `RunOutcomeUnknown`。
- 只有一個資料庫範圍，沒有租戶隔離，也沒有自動清理。
- skill 與沒有設定的 Tool 沒有版本。部署新內容後，執行中的任務會使用新內容。

## 執行測試

```sh
uv sync --locked --extra runtime --extra deepagents --extra temporal
set -a; . ./dev.env; set +a
uv run --no-sync python -m unittest discover -s tests -v
```

沒有設定環境變數時，會跳過需要服務的 `test_agent_runtime`。
