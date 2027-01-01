# 使用說明

用 `agent.profile()` 組合 Hook、Tool 與 skill，再用 `run()` 執行。第一次使用請先照 [README](../README.md#五分鐘試跑) 試跑一次。

## 寫 Hook、Tool 與模型

把定義放在可匯入的模組最上層，啟動 Worker 時用 `--app` 指定這個模組。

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


agent.skill("order_summary", "依序說明訂單編號、狀態，最後才列出地址。")


@agent.model("default")
def build_model():
    return ChatAnthropic(model="...")  # 任何 LangChain chat model
```

**Hook**

- 可用的掛點是 `before_model`、`after_model`、`before_tool`、`after_tool`，每個掛點收到的資料見[架構](architecture.md#四個掛點)。
- 回傳修改後的同型別 Context 會改變後續資料，回傳 `None` 表示只觀察。
- 多個 Hook 依清單順序執行，後面的 Hook 看到前面修改後的結果。
- Hook 的行為改變時增加 `version`。
- 用 `@agent.hook(名稱, stage="check")` 標示 `before_tool` 的角色後，順序放錯會在建立 Agent 時報錯，見[標示 Hook 的角色](capability-packaging.md#標示-hook-的角色)。
- 在 `before_model` 用 `context.tool_names` 取得這次請求的工具名稱，用 `context.append_system_text(文字)` 取得附加提示詞後的 Context。
- `after_tool` 可從 `context.arguments` 讀取呼叫參數，不能修改。內容是 Hook 改寫後、型別轉換前的值，例如 Tool 收到整數 `1` 時，這裡可能是文字 `"1"`。`before_tool` 補上的參數看得到。改寫後仍省略的參數不會由 Tool 的預設值補入。
- `before_tool` 可以不執行 Tool 就回應，見[由 Hook 直接回應](#由-hook-直接回應)。

**Tool**

- 不需要設定時寫成函式，需要時寫成 frozen dataclass 並實作 `__call__`。
- `idempotent=True` 表示重複執行沒有害處，失敗時最多嘗試三次。沒有標示的 Tool 只執行一次。
- 會阻塞的 Tool 請寫成一般函式 `def`。`async def` 內阻塞超過 20 秒，會被當成 Worker 中斷。
- 可預期的失敗請拋出 `agent.ToolError`，訊息會回給模型，任務繼續。
- 要保存資料的 Tool 請用任務編號區分，見[分開每次任務的資料](#分開每次任務的資料)。

**設定**

- Hook 與 Tool 的設定只能是文字、數字、布林、`None`、list，以及以文字為鍵的 dict。
- 設定會存進 PostgreSQL，不要放金鑰。

## 由 Hook 直接回應

`before_tool` 可以拒絕一次呼叫，或直接給結果。Tool 不會執行，模型以同一個 call ID 收到回應，任務繼續。

```python
@agent.hook("payment.guard")
@dataclass(frozen=True)
class PaymentGuard:
    limit: int = 100

    async def before_tool(self, context):
        if context.tool_name != "pay":
            return None
        if context.arguments["amount"] > self.limit:
            raise agent.ToolError(f"單筆上限是 {self.limit}")  # 拒絕，模型可以改正
        if saved := await cache.get(context.run_id, context.arguments):
            return context.respond(saved)  # 直接給結果
```

| 在 `before_tool` | Tool | 任務 |
| --- | --- | --- |
| 回傳 `None` 或修改後的 Context | 執行 | 繼續 |
| 拋出 `agent.ToolError` | 不執行，模型收到錯誤訊息 | 繼續 |
| 回傳 `context.respond(結果)` | 不執行，模型收到結果 | 繼續 |
| 拋出其他錯誤 | 不執行 | 以 `HookFailed` 結束 |

- **順序很重要。** 第一個回應的 Hook 之後，其他 `before_tool` 不再執行。權限檢查要排在快取之前，否則會被跳過。
- 拒絕與直接回應仍會經過 `after_tool`，此時 `context.result_metadata["tool_executed"]` 是 `False`。
- **只靠 `after_tool` 會漏記。** 參數驗證失敗、Tool 拋出 `agent.ToolError` 以外的例外，或模型要求未掛載的工具時，都不會觸發 `after_tool`。稽核還要核對分派、驗證與步驟錯誤，見[工具呼叫對照](platform-hooks.md#本專案的執行與保存順序)。
- Hook 執行時還沒有檢查模型給的參數，讀取前請自行確認。
- 結果只能是可轉成 JSON 的資料。
- 保存的對話不會標示 Tool 沒有執行。
- 若 Tool 已執行，`after_tool` 無法撤銷已發生的副作用。在這個掛點拋出錯誤會結束任務。

## 分開每次任務的資料

Tool 若把資料存在共用的地方，要用任務編號 `run_id` 區分，否則可能讀到別次任務的資料。宣告一個型別為 `agent.ToolContext` 的參數，執行環境會填入：

```python
@agent.tool("fetch_report", idempotent=True)
async def fetch_report(ref: str, context: agent.ToolContext) -> str:
    """讀取先前存放的報告。"""
    return await storage.read(context.run_id, ref)
```

- 模型看不到 `context`，也不能自己填。參數名稱可以自訂，每個 Tool 只能宣告一個。dataclass 寫法的 Tool 在 `__call__` 宣告。
- 四個掛點的 Hook 直接用 `context.run_id`，值與 Tool 收到的相同，也等於 `result.run_id`。Hook 只能讀，不能改。
- 重試、換 Worker 或長任務接續後，`run_id` 都不變。
- 單獨測試 Tool 時，自己傳入 `agent.ToolContext(run_id="test")` 即可。

使用時請留意：

- **系統只提供編號，不會自動隔離。** 存與取都要用 `run_id` 區分。
- **不能當成權限依據。** 它代表哪一次執行，不代表哪個使用者。
- **不要改用 `execution_id`。** 長任務接續後它會改變，先前存的資料就找不到了。
- **同一個任務內，不同輪的 `tool_call_id` 可能重複。** 需要唯一代號時請自行產生。
- **Tool 內啟動的子 Agent 有自己的 `run_id`**，不會自動讀到父任務的資料。
- 只有 `agent.profile()` 會提供 `run_id`。在[本機 Deep Agents](middleware.md) 執行的 Hook 會得到 `None`，使用前請先檢查。

## 建立與執行 Agent

```python
assistant = agent.profile(
    system_prompt="只根據查詢結果回答。",
    skills=["order_summary"],
    tools=[lookup_order, ReadDocument(allowed=["faq"])],
    hooks=[MaskField("phone")],
)
result = await assistant.run("訂單 A123 到貨了嗎？")
```

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `name` | `"agent"` | 方便辨識的名稱 |
| `model` | `"default"` | 以 `@agent.model(名稱)` 註冊的模型 |
| `system_prompt` | 空字串 | 固定的角色與限制 |
| `skills` | 無 | 以 `agent.skill()` 註冊的名稱，全文依序接在 system prompt 後面 |
| `tools` | 無 | 已註冊的函式、dataclass 實例，或只安裝在 Worker 上的 Tool 名稱 |
| `hooks` | 無 | 已註冊的 Hook 實例 |
| `model_settings` | 無 | 可設定 `temperature`（0 到 2）與 `max_output_tokens` |
| `max_turns` | `8` | 模型最多可呼叫的輪數 |

每次 `run()` 是一個獨立任務。結果包含：

| 欄位 | 內容 |
| --- | --- |
| `text` | 答案 |
| `messages` | 保存的對話，不含 `before_model` 對當次請求的修改 |
| `turns` | 使用的輪數 |
| `run_id` | 任務編號，與 Hook 和 Tool 收到的相同 |

## 選擇 skill 的載入方式

| 方式 | 模型看到的內容 | 適合 |
| --- | --- | --- |
| `agent.skill()` 搭配 `skills=[...]` | 每輪都有全文 | 少量、每次都要遵守的指引 |
| `skills()` 能力 | 每輪只有名稱與簡述，需要時才讀全文 | 數量多或篇幅長的指引 |

兩種方式各自獨立，用其中一種註冊的 skill 不會出現在另一種。

### 按需載入

每個技能一個 `skills/<名稱>/SKILL.md`，檔頭需有 `name` 與 `description`，與 Deep Agents 的目錄格式相同。

```python
from agent_hook_framework import agent
from agent_hook_framework.skills import skills

assistant = agent.profile(**skills("skills", only=["order_summary"]))
```

- Worker 的 `--app` 模組要匯入 `agent_hook_framework.skills`，Hook 與 Tool 才會註冊。技能內容隨任務傳送，新增或修改技能不必重啟 Worker。
- 匯入後 `read_skill` 這個 Tool 名稱即被占用，自己的 Tool 請用其他名稱。
- 技能目錄內的其他文字檔會成為附檔。在 `SKILL.md` 寫相對路徑（例如 `reference/codes.md`），模型需要時才讀取。隱藏檔不會載入，非文字檔、超過 100 KB 的檔案與符號連結附檔會略過並記錄警告。
- 傳給 `skills()` 的根目錄可以是符號連結。要載入的技能子目錄或 `SKILL.md` 如果是符號連結，建立能力時會報錯。原本透過連結共用技能時，請改成直接指定來源根目錄，或將技能複製到目錄內。
- `only` 是這個 profile 的允許清單，省略時允許整個目錄。名稱打錯時會在建立時列出可用名稱。
- `description` 是模型判斷要不要讀取的唯一依據，請寫「何時使用」。
- 技能也可直接寫在程式裡：`skills(Skills([Skill("order_summary", "何時使用", "完整指引")]))`。從目錄讀取需要 PyYAML，已隨 `runtime` 與 `deepagents` extra 安裝。
- 技能全文與附檔會隨每次任務存進 PostgreSQL，不要放機密。

可執行的範例與各種組合的比較見[技能實驗](skills-experiment.md)。如果也使用 LangChain，可以沿用同一個技能目錄與 `only` 允許清單，做法見[跨框架的技能按需讀取](portable-hooks.md#技能按需讀取)。

## 壓縮長對話

`compaction()` 讓模型用自己寫的摘要取代較早的對話，之後的請求就不會一直變長：

```python
from agent_hook_framework.conversation import compaction

assistant = agent.profile(**compaction(trigger_tokens=50_000))
```

- 對話估計超過 `trigger_tokens` 時，請求結尾會提醒模型先整理重點。模型也可以提早主動壓縮。
- 壓縮後，模型看到的是原始任務、摘要、壓縮前一輪，以及之後的內容。完整原文仍在 `result.messages` 與 PostgreSQL。
- **這是提醒，不是強制。** 模型不理會時任務照常進行，請求會繼續變長。門檻請設得比模型上限低很多。
- 單獨壓縮會用掉一輪，長任務請提高 `max_turns`。
- token 數依文字長度估算：四個英文字元或一個中文字算一個，不含 system prompt 與工具說明。
- 單一結果就超過模型上限時無法補救。

## 待辦清單

`todos()` 讓模型為多步驟的任務建立清單，並在之後的每次請求看到最新狀態：

```python
from agent_hook_framework.capabilities import combine
from agent_hook_framework.conversation import compaction, todos

assistant = agent.profile(**combine(compaction(), todos(), tools=[lookup_order]))
```

- 清單只屬於這次任務，壓縮後仍會保留。
- 是否使用清單由模型決定。

這兩個能力共通的注意事項：

- Worker 的 `--app` 模組要匯入 `agent_hook_framework.conversation`。匯入後 `compact_conversation` 與 `write_todos` 這兩個 Tool 名稱即被占用。
- 會改寫 `context.messages` 的自訂 Hook，請保持工具呼叫與結果成對。要看到最後送出的內容，請把 Hook 排在這些能力之後。

可執行的範例在 [`examples/long_task`](../src/agent_hook_framework/examples/long_task)。先啟動 Worker，再比較兩種執行方式：

```sh
uv run --no-sync python -m agent_hook_framework.worker --app agent_hook_framework.examples.long_task.capabilities
# 另一個終端機
uv run --no-sync python -m agent_hook_framework.examples.long_task.run
uv run --no-sync python -m agent_hook_framework.examples.long_task.run --no-compaction
```

兩次答案相同，Worker 的終端機會印出每次請求的大小。與原生 Deep Agents 的差異見[實驗結果](capability-experiments.md)。

## 組合能力

`skills()` 這類函式會同時提供 Hook 與 Tool，稱為能力。要再加上自己的 Hook 或 Tool 時，用 `combine()`：

```python
from agent_hook_framework.capabilities import combine
from agent_hook_framework.skills import skills

assistant = agent.profile(
    **combine(skills("skills"), hooks=[MaskField("phone")], tools=[lookup_order]),
)
```

能力的 Hook 先執行，自己的 Hook 在後。兩份能力帶有同名 Tool 時會報錯。順序調整、同名處理與如何封裝自己的能力，見[能力封裝](capability-packaging.md)。

## 使用 MCP 工具

應用端與 Worker 都要安裝 MCP 支援（`uv sync --locked --extra runtime --extra mcp`）。先在雙方都會匯入的模組登記 Server，例如在 `order_app.py` 加入以下內容，並讓 Worker 以 `--app order_app` 載入。

```python
from agent_hook_framework.mcp import mcp_server

mcp_server("orders", "https://orders.example/mcp", token_env="ORDERS_MCP_TOKEN")
```

將範例網址換成實際端點。兩端都要設定 `ORDERS_MCP_TOKEN`，不要把憑證寫入網址或 Profile。不同權限請使用不同的登記名稱與環境變數。

在應用的 async 函式裡取得工具，再和其他能力組合。以下假設前面的 `MaskField` 也定義在 `order_app.py`。

```python
from order_app import MaskField
from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.mcp import mcp_tools

orders = await mcp_tools("orders", only=["lookup_order"], repeatable=["lookup_order"])
assistant = agent.profile(**combine(orders, hooks=[MaskField("address")]))
result = await assistant.run("訂單 A123 到貨了嗎？")
print(result.text)
```

- `only` 限定掛載的工具，省略時載入該憑證能看見的全部工具。實際授權由 Server 檢查。
- `repeatable` 只列出重複執行也安全的工具。收到 `RunOutcomeUnknown` 時，先向 Server 查證執行結果，再決定是否重送。
- `mcp_tools()` 讀取當下的清單。要更新工具，請重新呼叫它並建立新 Profile。同名工具可用 `prefix` 區分。

可直接執行的本機 Server、Worker 和應用範例見 [MCP 試跑](mcp.md#試跑)。

## 遮蔽 Tool 結果

`FilterResultHook` 以正規表示式遮蔽 Tool 的結果：

```python
from agent_hook_framework.skills import FilterResultHook

hooks = [FilterResultHook([r"09\d{2}-\d{3}-\d{3}"], tools=["lookup_order"])]
```

- 省略 `tools` 時套用到所有 Tool。
- 不處理字典的鍵與 `result_metadata`。
- 需要觀察遮蔽後結果的 Hook 要排在它後面。排在前面的 Hook 仍看得到原文。
- Worker 的 `--app` 模組同樣要匯入 `agent_hook_framework.skills`。

## 執行環境設定

| 環境變數 | 用途 | 沒設定時 |
| --- | --- | --- |
| `TEMPORAL_ADDRESS` | Temporal 位址 | 報錯 |
| `TEMPORAL_NAMESPACE`、`TEMPORAL_API_KEY`、`TEMPORAL_TLS_*` | [Temporal 官方設定](https://docs.temporal.io/references/client-environment-configuration) | Temporal 預設值 |
| `AGENT_HOOK_QUEUE` | 對應裝有這個應用模組的 Worker | 報錯 |
| `AGENT_HOOK_STORE` | PostgreSQL 位址 | 報錯 |
| `AGENT_HOOK_START_TIMEOUT` | 等待 Worker 接手的秒數 | 10 |

應用端與 Worker 使用同一組設定。同一個 queue 的 Worker 要載入相同的模組。資料表由 Worker 首次啟動時建立。本機服務的設定在 [`dev.env`](../dev.env)。

## 錯誤

所有錯誤都繼承 `agent.AgentError`。任務建立後的錯誤帶有 `run_id`。

| 錯誤 | 意思 |
| --- | --- |
| `ProfileError` | Hook、Tool 或參數不合格，訊息指出位置 |
| `RuntimeNotConfigured` | 缺少或填錯環境變數，或沒有安裝 `runtime` extra |
| `RuntimeUnavailable` | 連不上服務，或沒有 Worker 接手；沒有執行任何步驟 |
| `CapabilityUnavailable` | Worker 未載入 Profile 用到的能力，或無法取得 MCP 工具清單 |
| `HookFailed` | Hook 拋錯，`hook` 與 `point` 指出是哪一個、在哪個掛點 |
| `ModelFailed`、`ToolFailed` | 重試後仍失敗，或結果無法使用。若能確認 MCP 工具未送出，會以 `ToolFailed` 說明 |
| `TurnLimitExceeded` | 用完 `max_turns` 仍要求 Tool |
| `RunOutcomeUnknown` | 無法確認 Tool 或任務是否完成，重試前請先查證 |

模型要求沒有掛載的 Tool、參數不符，或 Tool 與 `before_tool` 拋出 `agent.ToolError` 時，錯誤會以同一個 call ID 回給模型，任務繼續。

## 目前限制

- MCP 目前只支援 Streamable HTTP，需驗證時使用固定 Bearer Token。圖片、聲音與二進位結果會回報格式錯誤，工具可能已執行。
- 同一輪的 Tool 依序執行。
- 不支援附件、串流、跨任務的對話與記憶，以及模型的 `thinking_level`。
- 有副作用的 Tool 沒有去重。執行途中中斷時會回報 `RunOutcomeUnknown`。
- 不支援人工審批。Hook 可以拒絕執行，但無法暫停後恢復。
- [`from_middleware(...)`](middleware.md) 產生的 Hook 不能掛到 `agent.profile()`。
- 只有一個資料庫範圍，沒有租戶隔離，也沒有自動清理。
- 以 `agent.skill()` 註冊的 skill 與沒有設定的 Tool 沒有版本。部署新內容後，執行中的任務會使用新內容。
- 尚未用真實模型測試。
