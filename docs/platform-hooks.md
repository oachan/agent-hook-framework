# 在平台管理的 Loop 上使用 Hook 與 Tool

平台提供 Profile 與 Loop，能力作者交付 Hook 與自訂 Tool。先看能力需要改變哪一步。只查資料，可以讓 Tool 自己驗權。要改變模型看到的內容，得確認平台會採用 Hook 的回傳值。要暫停任務等人核准，還需要能保存進度並恢復執行。

## Hook 最低需求

[研究範圍](https://github.com/oachan/agent-hook-framework/issues/30)參考 [Microsoft Agent Hooks](https://learn.microsoft.com/en-us/agent-framework/agents/agent-hooks) 的執行時機與回傳方式。下表是給平台組的確認清單。**正式平台的讀寫、阻擋、順序、失敗處理與保存時機均未確認。** 每列都要分開確認，不能從掛點名稱推定行為。

| 掛點 | 能讀什麼、改什麼？ | 能擋什麼？ | 執行順序與保存時機 | 失敗時要確認的事 |
| --- | --- | --- | --- | --- |
| start turn | 能讀寫哪些本輪資料？ | 未確認 | 在哪一步觸發？在首次保存前或後？ | 未確認 |
| `before_model` | 能讀模型、當輪工具、系統提示與各角色完整歷史，改提示與訊息嗎？ | 能取消這次模型請求嗎？ | 組好請求後、送出前執行嗎？原文何時保存？改寫會留到下輪嗎？ | 改寫失敗仍會把原文送給模型嗎？ |
| `after_model` | 能讀取並改寫回覆文字、工具名稱與參數，同時保留 call ID 嗎？ | 能攔下回覆或取消工具分派嗎？ | 在保存及分派前執行嗎？串流文字會在改寫前送給使用者嗎？ | 逾時仍會送出文字、保存原回覆或執行工具嗎？ |
| `before_tool` | 能讀工具名稱、call ID 和最終參數，改參數嗎？ | 能在副作用前拒絕嗎？能另行直接回應嗎？ | 參數驗證、驗權、查快取與執行的先後為何？保存哪一版參數？ | 驗權失敗或逾時還會執行嗎？拒絕原因會回給模型嗎？ |
| `after_tool` | 能讀結果、狀態與執行標記，改結果嗎？ | 能阻止結果回送嗎？ | 哪些錯誤與短路會觸發？在結果保存與回送模型前嗎？ | 遮蔽失敗會送出或保存原值嗎？會重做工具嗎？ |
| end turn | 能讀寫哪些本輪資料？ | 未確認 | 在哪一步觸發？在最後保存及送出前或後？ | 未確認 |

start turn 與 end turn **平台有、SDK 目前不用**，只需先確認可讀寫的內容與觸發時機。其餘四個掛點還要確認多個 Hook 的執行順序、例外或回傳格式錯誤時是否繼續，以及代管工具、子 Agent、重試是否走同一路徑。

### 如何確認改寫與阻擋生效

用合成資料逐站比對。括號內是 [portable_hooks 的權限名稱](../packages/portable_hooks/src/portable_hooks/needs.py)，只涵蓋列出的操作。

- `before_model`：讀模型（`before_model.model:read`）、工具（`before_model.tools:read`）、完整歷史（`before_model.history:read`），改訊息（`before_model.messages:modify`）與系統提示（`before_model.system_prompt:modify`）。在不同角色放入不同標記，核對測試模型實收的請求。
- `after_model`：比對腳本模型原回覆、第一段送出的文字、保存內容與工具實收參數。改工具呼叫時，逐一核對 call ID。這個掛點目前沒有對應的權限名稱。
- `before_tool`：讀名稱與參數（`before_tool.call:read`）、改參數（`before_tool.arguments:modify`）、拒絕（`before_tool.call:refuse`）。用計數器確認拒絕與直接回應都執行零次，模型以原 call ID 分別收到錯誤與成功結果。
- `after_tool`：讀結果（`after_tool.result:read`）、改結果（`after_tool.result:modify`）。比對工具原始結果、保存值及下一輪模型實收內容。另查實際寫入次數，改結果無法撤銷寫入。

直接回應與保存時機也沒有對應的權限名稱。必要權限缺少證據就標為未確認，先不列入[可提供的權限](portable-hooks.md#缺少權限時拒絕啟用)。

### 本專案的執行與保存順序

[Client](../src/agent_hook_framework/runtime/client.py) 在啟動 Workflow 前已保存任務與 Profile 設定。`before_model` 只改當輪請求。若原文不能落庫，要在交給 `run()` 前處理，並另查上游紀錄。

[模型與工具步驟](../src/agent_hook_framework/runtime/activities.py)先取得完整模型回覆，經 `after_model` 後才保存。後續分派以回傳的 `tool_calls` 為準。這時參數已隨模型回覆保存，`before_tool` 改寫不會回頭更新它。正常回傳的結果經過 `after_tool` 才保存為工具訊息，下一輪再讀取。參數不符與工具未掛載時，執行環境直接保存錯誤訊息，略過 `after_tool`。

下表只列已進入工具步驟的呼叫。若最後一輪（`max_turns`）仍有工具呼叫，[Loop](../src/agent_hook_framework/runtime/workflow.py) 會回傳 `completed=False`，不分派工具，兩個工具掛點都不執行。

| 一次工具呼叫 | `before_tool` | `after_tool` | 處理結果 |
| --- | --- | --- | --- |
| Tool 成功或拋出 `agent.ToolError` | 有 | 有 | 分別回傳成功或錯誤 |
| `before_tool` 拋出 `agent.ToolError` 或直接回應 | 有 | 有 | 跳過 Tool，分別回傳錯誤或成功 |
| 參數未通過執行前驗證 | 有 | 無 | 跳過 Tool，回傳參數錯誤 |
| Tool 拋出其他例外 | 有 | 無 | 步驟失敗，依錯誤與工具設定決定是否重試 |
| 模型指定 Profile 未掛載的工具 | 無 | 無 | 跳過 Tool，回傳工具不可用 |

因此只看 `after_tool` 既會漏掉失敗，也可能把快取命中算成工具執行。完整稽核還要查分派、驗證及步驟錯誤，實際副作用要向 Tool 或後端核對。

## Harness 封裝指引

### 用一份設定提供 Skills 目錄和讀取工具

在儲存庫根目錄執行。這段只建立 Profile，使用[範例技能](../src/agent_hook_framework/examples/on_demand_skills/skills/order_summary/SKILL.md)，不會呼叫模型。

```python
from agent_hook_framework import agent
from agent_hook_framework.skills import skills

source = "src/agent_hook_framework/examples/on_demand_skills/skills"
support = agent.profile(**skills(source, only=["order_summary"]))
```

1. **業務規則**決定哪些技能可見、哪些名稱和檔案可讀。用同一份允許清單篩選資料，讀取時只查選出的內容，不能靠隱藏目錄限制存取。
2. **接合層**把名稱與說明放進 `before_model` 的系統提示，將 `read_skill` 的參數交給讀取規則，再把拒絕轉成框架的工具錯誤。換框架時，保留規則，調整欄位和回傳方式。
3. **能力工廠** [`skills()`](../src/agent_hook_framework/skills.py) 一次建立目錄 Hook 與讀取 Tool。要加入其他能力時用 [`combine()`](capability-packaging.md#使用)。實際執行時 Worker 要載入技能模組與模型。按需讀取只限制何時把全文送給模型，技能內容仍會隨設定保存。

### 放行、改寫、拒絕與直接回應

以下用 [HookDispatcher](../src/agent_hook_framework/core/dispatcher.py) 在本機檢查四種回傳方式。假設查詢工具只收一個代碼，允許清單與快取都屬於同一個已驗權的範圍。第一個 Hook 整理參數，第二個依整理後的值檢查權限，通過才查快取。

```python
import asyncio
from dataclasses import replace

from agent_hook_framework import agent
from agent_hook_framework.core import HookDispatcher, ToolRequestContext


class Normalize:
    async def before_tool(self, context):
        if context.tool_name != "lookup":
            return None
        code = context.arguments.get("code")
        if set(context.arguments) != {"code"} or not isinstance(code, str):
            raise agent.ToolError("請提供一個文字代碼")
        if code == code.strip():
            return None  # 放行
        return replace(context, arguments={"code": code.strip()})  # 改寫


class CheckAccess:
    async def before_tool(self, context):
        if context.tool_name != "lookup":
            return None
        code = context.arguments["code"]
        if code not in {"A", "B"}:
            raise agent.ToolError("無權查詢")  # 拒絕
        if code == "B":
            return context.respond("已快取的指引")  # 直接回應
        return None


async def check():
    hooks = HookDispatcher([Normalize(), CheckAccess()])

    async def prepare(code):
        request = ToolRequestContext(
            {"code": code}, tool_name="lookup", tool_call_id="c1", invocation_id="i1"
        )
        return await hooks.before_tool(request)

    assert (await prepare("A")).arguments == {"code": "A"}
    assert (await prepare(" A ")).arguments == {"code": "A"}
    denied = await prepare(" C ")
    cached = await prepare(" B ")
    assert denied.result == "無權查詢" and denied.result_metadata["status"] == "error"
    assert cached.result == "已快取的指引" and cached.result_metadata["status"] == "success"
    for reply in (denied, cached):
        assert reply.tool_call_id == "c1" and reply.result_metadata["tool_executed"] is False


asyncio.run(check())
```

回傳 `None` 保留目前的參數，改寫則回傳同型別的新 Context。拒絕與[直接回應](usage.md#由-hook-直接回應)都會略過後續 `before_tool` 和 Tool 本身，包括 Tool 的參數驗證。若把快取放在驗權前，未授權的呼叫也可能取得資料。無法保證順序時，停用這條快取捷徑，改由自有 Tool 或後端依可信身分和最終參數驗權。

## 能力相容性矩陣

同一列可分別標示已驗證的行為與待確認的條件。**已實測**只涵蓋來源所列的本機實驗情境，**推論**指依現有行為推估的移植條件，**未確認**表示仍缺平台保證或完整驗證。沒有一列代表正式平台已通過測試。

| 能力 | 最低條件 | 條件不足時能保留什麼 | 依據 |
| --- | --- | --- | --- |
| 授權後查詢指引 | 自訂 Tool、可信身分與資料來源 | 不能改提示時，Tool 仍自行驗權。缺可信身分時只提供公開指引（推論） | 已實測無權限時正文讀取零次 [#6](https://github.com/oachan/agent-hook-framework/issues/6) |
| Skills 目錄與按需讀取 | 能改系統提示、讀當輪工具並掛載讀取 Tool | 缺提示改寫權，可另用自行驗權的 Tool 按名稱查詢。缺讀取 Tool，只顯示名稱與說明，沒有讀取提示或全文。完整 Skills 缺任一條件就不應啟用，替代做法須另選 | `agent.profile()` 已實測，與原生 Deep Agents 部分等價。跨框架移植未確認 [#28](https://github.com/oachan/agent-hook-framework/issues/28)、[技能實驗](skills-experiment.md) |
| 動態提示 | 可讀所需欄位並改系統提示 | 唯讀只能觀察，不能調整提示 | 已實測 [#22](https://github.com/oachan/agent-hook-framework/issues/22)、[跨框架對照](portable-hooks.md#行為與限制) |
| 自行遮蔽當輪訊息 | `before_model.history:read`、`before_model.messages:modify` | 唯讀無法阻止原文送給模型 | 最低條件為推論。[#22](https://github.com/oachan/agent-hook-framework/issues/22) 已實測當輪模型輸入遮蔽 |
| 直接使用 [`RedactHook`](../packages/portable_hooks/src/portable_hooks/adapters/agent_profile.py) | 除上述兩項，還需 `after_tool.result:read`、`after_tool.result:modify` | 缺任一項就拋出 `NotSupported`，不啟用 | 已實測[權限檢查](../packages/portable_hooks/src/portable_hooks/needs.py)，不保證完整狀態都已遮蔽 |
| 工具呼叫規則 | 能檢查最終參數並在執行前拒絕 | 可在自有 Tool 驗權，無法涵蓋繞過它的代管工具 | 已實測 [#22](https://github.com/oachan/agent-hook-framework/issues/22)、[工具規則](portable-hooks.md#行為與限制) |
| MCP 工具 | 自訂 Tool、Client、Server 連線與授權 | 缺連線或權限就不能執行遠端操作，本機工具仍可獨立使用 | 已實測 [#17](https://github.com/oachan/agent-hook-framework/issues/17)、[Streamable HTTP 實驗](mcp.md) |
| Backend 與共用資源 | 儲存、任務隔離、資源建立與釋放 | 未確認隔離與回收前，逐次建立資源，不跨任務共用 | [Backend 實驗](portability-inventory.md#backend)已實測用 `run_id` 隔離，接續後仍可取回。只用 `tool_call_id` 曾跨任務誤讀。資源共用與回收未確認 [#19](https://github.com/oachan/agent-hook-framework/issues/19) |
| 模型在 Tool 參數寫摘要 | Tool 收摘要，Hook 讀歷史並裁切當輪訊息，無須另存摘要 | 模型可忽略提醒。不能改訊息時只能留下摘要，請求不會變短 | 已實測 [#8](https://github.com/oachan/agent-hook-framework/issues/8)、[工具觸發壓縮](portability-inventory.md#compaction) |
| 自動摘要與壓縮 | 摘要模型、訊息改寫、保存摘要與截斷位置 | 可注入現成摘要，缺狀態時可能重複摘要 | 已實測 [#8](https://github.com/oachan/agent-hook-framework/issues/8)、[自動摘要](portability-inventory.md#summary) |
| 跨任務記憶 | 持久儲存、可信的使用者或專案範圍 | 只能從本次任務歷史重建，不能承諾跨任務沿用 | 已實測以共用字典跨任務讀寫，依 Profile 設定隔離範圍。持久儲存與身分驗證未確認 [#19](https://github.com/oachan/agent-hook-framework/issues/19)、[記憶實驗](capability-experiments.md#memory) |
| 單一 Tool 重試 | 在自有 Tool 內包裝重試，寫入須能安全重做 | 外層 Hook 看不到每次嘗試。無法安全重做時只呼叫一次，結果不明就先查證 | 已實測 [#8](https://github.com/oachan/agent-hook-framework/issues/8)、[多次呼叫](wrap-experiment.md#多次呼叫) |
| 模型重試與備援 | 平台開放模型設定或允許包裝模型呼叫 | 只能沿用平台既有策略，無法自行指定重試或切換模型 | 已實測在註冊的模型內重試與切換備援。平台是否允許自訂模型設定或包裝模型呼叫未確認 [#8](https://github.com/oachan/agent-hook-framework/issues/8)、[模型封裝實驗](wrap-experiment.md#包住模型呼叫的-middleware) |
| 人工核准與 LangGraph 恢復 | 可信核准來源、持久 checkpoint、圖的暫停與恢復入口。接續原任務另需外層 Loop 支援 | 保留圖的 runtime，可在任務外恢復圖，將結果交給新任務。無法核准就拒絕操作 | [#6](https://github.com/oachan/agent-hook-framework/issues/6) 已實測暫停轉為工具錯誤，恢復圖不會接續原任務，暫停前的寫入可能重複 |
| 子 Agent | 委派 Tool 與子 Agent 的執行環境 | 只有 Hook 或缺執行環境都無法啟動子 Agent。能委派時，父層只能攔截委派與回傳，子層要另掛檢查 | 已實測 [#8](https://github.com/oachan/agent-hook-framework/issues/8)、[子 Agent 實驗](portability-inventory.md#subagent) |

[#28](https://github.com/oachan/agent-hook-framework/issues/28) 仍在修正中。遮蔽當輪訊息不代表保存的狀態也已遮蔽。[LangChain 接合層](../packages/portable_hooks/src/portable_hooks/adapters/langchain.py) 會在存入狀態前遮蔽工具結果的正文（`content`），包括 `Command` 的 `messages` 中以字典表示的工具訊息。使用者訊息與模型回覆仍以原文保存，`artifact`、附加欄位與 `Command` 更新的其他狀態欄位也不在保證範圍，詳見[行為與限制](portable-hooks.md#行為與限制)。
