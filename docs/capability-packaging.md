# 把 Harness 功能封裝成能力

對應 [issue #2](https://github.com/oachan/agent-hook-framework/issues/2)。能力是一個普通函式：收設定，用 [`capability()`](#定義一個能力) 回傳 `agent.profile()` 需要的 `hooks` 與 `tools`。使用者只選能力與設定，不必知道內部掛了什麼。

## 使用

```python
from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.skills import skills

support = agent.profile(name="support", **skills("skills", only=["order_summary"]))
reviewer = agent.profile(name="reviewer", **skills("review_skills"))

# 加上自己的 Hook 與 Tool，或組合多份能力
audited = agent.profile(**combine(skills("skills"), hooks=[Audit()], tools=[lookup_order]))
```

- 同時要掛自己的 Hook 或 Tool 時用 `combine()`。Python 不允許 `**skills(...)` 與 `hooks=[...]` 並用，會直接報錯。
- 執行順序是各能力依傳入順序，最後才是自己的 Hook。想讓自己的 Hook 先執行，可把 `{"hooks": [Audit()]}` 放在第一個參數。
- 組合有問題時，`combine()` 會拋出 `agent.ProfileError` 並指出能力名稱，見[組合時的檢查](#組合時的檢查)。需要多個技能來源時，請先合成一份 `Skills`。
- `agent.profile(skills=[...])` 是另一個功能：它把指引全文直接放進每次請求。

可執行範例（先照[技能實驗](skills-experiment.md#試跑)啟動服務與 Worker）：

```sh
uv run --no-sync python -m agent_hook_framework.examples.on_demand_skills.two_agents
```

兩個 Agent 都有名為 `order_summary` 的技能，但各自回答不同的識別碼。

## 定義一個能力

把能力存成可匯入的模組，例如 `payment.py`。寫在直接執行的腳本裡會報錯，因為 Worker 要能匯入同一份定義：

```python
# payment.py
from dataclasses import dataclass

from agent_hook_framework import agent
from agent_hook_framework.capabilities import Capability, capability


@agent.hook("payment.limit", stage="check")
@dataclass(frozen=True)
class PaymentLimit:
    limit: int = 100
    applies_to = ("pay",)  # 沒有型別標註，所以不是設定

    async def before_tool(self, context):
        if context.tool_name != "pay":  # applies_to 不會過濾呼叫，這裡仍要判斷
            return None
        amount = context.arguments.get("amount")
        if type(amount) is not int or amount > self.limit:
            raise agent.ToolError(f"金額要是不超過 {self.limit} 的整數")


@agent.tool("pay")
def pay(amount: int) -> str:
    """付款。"""
    return f"已付款 {amount}"


def payment(limit: int = 100) -> Capability:
    return capability(
        "payment", hooks=[PaymentLimit(limit)], tools=[pay],
        needs=["before_tool.call:read", "before_tool.call:refuse", "agent.tools:register"],
    )
```

在同一個目錄的另一個檔案使用。這段只建立 Agent，可以直接執行：

```python
# app.py
from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.conversation import todos
from payment import payment

support = agent.profile(**combine(payment(limit=50), todos()))
print([tool["name"] for tool in support.spec["tools"]])  # ['pay', 'write_todos']
```

執行任務時，Worker 要加上 `--app payment --app agent_hook_framework.conversation`，並提供模型，見[使用說明](usage.md)。

| 欄位 | 用途 |
| --- | --- |
| 名稱 | 出現在錯誤訊息，讓使用者知道是哪個能力 |
| `hooks`、`tools` | 只需要一半時，省略另一半 |
| `needs` | 缺少就無法運作的平台權限，名稱見 [`PERMISSIONS`](../src/agent_hook_framework/capabilities.py)。由作者自行列出，不會從 Hook 推導。只接受 `PERMISSIONS` 裡的名稱，目前不支援自訂，其他名稱會在建立能力時報錯 |

直接回傳 `{"hooks": [...], "tools": [...]}` 的寫法仍可使用，但錯誤訊息只會顯示位置（例如 `capabilities[0]`），也無法檢查權限。

### 標示 Hook 的角色

有 `before_tool` 的 Hook 可以用 `stage` 說明它做什麼。執行順序必須是改寫、檢查、直接回應：

| `stage` | 做什麼 | 放錯的後果 |
| --- | --- | --- |
| `"rewrite"` | 修改參數 | 排在檢查後面時，改寫後的參數沒有再檢查 |
| `"check"` | 可能拒絕呼叫 | 排在直接回應後面時，檢查會被跳過 |
| `"answer"` | 不執行 Tool，直接給結果，例如快取 | 應排在最後 |

- 一個 Hook 同時改寫又檢查時，請拆成兩個。
- 只處理部分 Tool 時，用 `applies_to` 列出名稱，可以是類別屬性或 property。不同 Tool 的 Hook 之間不比較順序。沒有寫就視為處理所有 Tool，空清單則表示不處理任何 Tool。
- `applies_to` 只用來檢查順序，不會自動過濾呼叫，`before_tool` 裡仍要自己判斷。會把呼叫改到另一個 Tool 的 Hook，兩個名稱都要列出。
- **沒有標示 `stage` 的 Hook 不檢查順序。** 標示錯誤也無法察覺，重要的權限仍要在 Tool 或後端檢查。

### 組合時的檢查

| 情況 | 錯誤訊息 |
| --- | --- |
| 快取排在付款上限前面 | `payment must come before cache: ...` |
| 兩個能力提供同名 Tool | `guides and skills both provide the tool 'read_skill'; keep one` |
| 同一個能力用相同設定掛兩次（名稱、Hook 與 Tool 都相同） | `cache is mounted twice; keep one` |
| 平台缺少權限 | `payment cannot be enabled; the platform does not offer before_tool.call:refuse` |

順序錯誤時只報錯，不會自動重排，因此程式寫的順序就是執行順序。Hook 直接交給 `agent.profile()` 時也會檢查順序，訊息以 `hooks[0]` 這類位置表示。

要檢查平台是否提供能力需要的權限，把該平台的完整清單傳給 `offered`。沿用上面的 `payment.py`：

```python
# check_platform.py
from agent_hook_framework.capabilities import combine
from payment import payment

PLATFORM = ["before_tool.call:read", "before_tool.call:refuse", "agent.tools:register"]

combine(payment(), offered=PLATFORM)  # 權限足夠

try:
    combine(payment(), offered=["before_tool.call:read", "agent.tools:register"])
except ValueError as error:  # agent.ProfileError 也是 ValueError
    print(error)  # payment cannot be enabled; the platform does not offer before_tool.call:refuse
```

**沒有傳入 `offered` 時，不會比對平台是否提供權限**，但 `needs` 的名稱仍會檢查。`offered` 也只接受 `PERMISSIONS` 裡的名稱。清單要由人確認，見[缺少權限時拒絕啟用](portable-hooks.md#缺少權限時拒絕啟用)。本專案的 `agent.profile()` 提供所有權限，不必傳入。直接傳入的 `hooks` 與沒有名稱的能力沒有宣告權限，不在檢查範圍。

這些檢查假設平台會依清單順序執行 Hook。正式平台尚未確認，見[平台 Hook 最低需求](platform-hooks.md#hook-最低需求)。

## Skills 能力說明

| 項目 | 內容 |
| --- | --- |
| 設定 | `source`：技能目錄或 `Skills`。`only`：允許清單，省略時允許整個來源 |
| 提供的行為 | 每次請求加入一份技能名稱與描述；模型需要時才讀全文；拒絕清單外的技能 |
| 掛點與工具 | `before_model`（目錄）、`read_skill` Tool（讀取全文與附檔、授權） |
| 狀態範圍 | 無跨任務狀態。技能在建立 profile 時固定，隨每次任務存進 PostgreSQL |
| 限制 | 附檔只支援 100 KB 以內的 UTF-8 文字檔，一次傳回整份，不執行腳本 |

## 五組對照

前四組見[技能實驗結果](skills-experiment.md)。第五組只掛 `skills(...)`：

| 比較 | 結果 | 判定 |
| --- | --- | --- |
| 第五組與手動掛載 | 未點名、已點名、無關、無權限四種任務，模型輸入、工具呼叫、歷史與答案完全相同 | 等價 |
| 第五組與原生 Deep Agents | 未點名任務的答案與模型呼叫次數相同 | 部分等價，差異見技能實驗結果 |
| 兩個 Agent 並行，技能同名但內容不同 | 各自取得自己的內容，另一份未出現在請求或對話 | 不串用 |
| 加上獨立的觀測 Hook | 目錄仍只有一份。Hook 排在能力之後才看得到目錄 | 順序可控 |
| 移除能力 | 目錄與讀取工具同時消失，觀測 Hook 仍正常 | 無殘留 |

模型是只依可見文字決定的腳本，只驗證資料流，不代表真實模型的選擇品質。

## 封裝下一個功能

1. 列出原本 middleware 的行為，逐項問：是改寫模型看到的內容，還是要執行動作？前者放 Hook，後者放 Tool。
2. Hook 與 Tool 寫成 frozen dataclass，設定只放純資料。
3. 用一個函式收設定，由同一份資料產生 Hook 與 Tool，避免兩邊不一致，再用 [`capability()`](#定義一個能力) 寫明名稱與需要的權限。
4. 權限由 Tool 自己檢查，不依賴 Hook 是否掛上。會保存資料時，存與取都用 [`run_id`](usage.md#分開每次任務的資料) 區分。
5. 與手動掛載及原生行為各對照一次。

| 功能 | Hook | Tool | 還缺什麼 | 依據 |
| --- | --- | --- | --- | --- |
| Skills | 目錄 | 讀取全文與附檔、授權 | 圖片與執行腳本需要檔案存取或執行環境 | 已實測文字附檔，其餘為推論 |
| MCP 工具 | 選用，可攔截或遮蔽 | 由 Server 提供 | 每次呼叫重新連線，寫入結果不明時需另行查證 | [已實測 Streamable HTTP](mcp.md) |
| 圖文轉換 | 足夠 | 不需要 | 最終模型的能力資訊 | 已實測 |
| 工具排除 | 隱藏並攔截 | 可自行拒絕 | 無 | 已實測 |
| 人工審批 | 只能拒絕 | 不足 | 暫停、保存待審參數與恢復 | 已實測拒絕，恢復需流程控制 |
| TodoList | 重複最新清單 | 更新清單 | 無，清單取自對話紀錄。跨任務沿用才需要儲存 | 已實測，[`todos()`](usage.md#待辦清單) |
| Summarization，模型寫摘要 | 提醒並裁切當次請求 | 收下摘要 | 無，但模型可以不理會提醒 | 已實測，[`compaction()`](usage.md#壓縮長對話) |
| Summarization，自動產生 | 裁切當次請求 | 不需要 | 摘要模型，以及保存摘要與截斷位置的儲存 | 已實測 |
| Memory | 顯示記憶 | 更新記憶 | 跨任務儲存，以及經過驗證的使用者或專案範圍 | 已實測 |
| SubAgent | 列出子 Agent | 委派入口 | 中斷後重新等待子任務的方法 | 已實測，含中斷 |
| 模型重試與備援 | 不足 | 不適用 | 放進註冊的模型，見 [wrap 實驗](wrap-experiment.md#包住模型呼叫的-middleware) | 已實測 |

已實測的項目見[技能實驗](skills-experiment.md)、[移植盤點](portability-inventory.md)與[能力實驗](capability-experiments.md)，模型都是固定腳本。

狀態只屬於單次任務時，可以讓模型把它寫在 Tool 參數裡，再由 Hook 從對話紀錄取回，不需要儲存服務。`compaction()` 與 `todos()` 都用這個方法。

## 做成套件交給其他專案

對應 [issue #8](https://github.com/oachan/agent-hook-framework/issues/8)。[`examples/order_skills`](../examples/order_skills) 把一個 Deep Agents 格式的技能目錄（含附檔）做成 Python 套件。

**作者**

| 項目 | 做法 |
| --- | --- |
| 技能目錄 | `SKILL.md` 與文字附檔原樣放進套件，內文的相對路徑不必修改 |
| 入口 | 一個回傳能力的函式，例如 `order_skills(only=[...])` |
| 註冊 | 套件匯入 `agent_hook_framework.skills`，Worker 就能用 `--app order_skills` 載入 |
| 依賴 | `agent-hook-framework[runtime]`，不需要 Deep Agents |
| 狀態與清理 | 無跨任務狀態。技能內容會隨每次任務存進 PostgreSQL，目前沒有自動清理 |

隱藏檔（例如 `.env`）與 `__pycache__` 不會載入。非文字檔、超過 100 KB 的檔案與符號連結會略過，並記錄警告。根目錄可以是符號連結，要載入的技能子目錄或 `SKILL.md` 是符號連結時會報錯。目前不檢查硬連結，會視為一般檔案。

**接收者**

```python
from order_skills import order_skills

support = agent.profile(name="support", **order_skills(only=["order_summary"]))
refunds = agent.profile(name="refunds", **order_skills(only=["refund_policy"]))
```

不需要複製原專案，也不需要知道內部的 Hook 與 Tool。仍需完成兩件事：在 Worker 加上 `--app order_skills`，以及提供自己的模型。應用端與 Worker 都要安裝這個套件。

在乾淨環境重跑（先在專案根目錄啟動服務並載入 `dev.env`）：

```sh
uv build --wheel -o /tmp/order-demo/dist .
uv build --wheel -o /tmp/order-demo/dist examples/order_skills
cp examples/order_skills/receiver.py /tmp/order-demo/
cd /tmp/order-demo
uv venv
uv pip install dist/*.whl 'agent-hook-framework[runtime]' --find-links dist
.venv/bin/python -m agent_hook_framework.worker --app order_skills --app agent_hook_framework.examples.on_demand_skills.capabilities
```

另一個終端機載入 `dev.env` 後，在 `/tmp/order-demo` 執行 `.venv/bin/python receiver.py`。`support` 會先讀指引再讀附檔，`refunds` 要求 `order_summary` 時會被拒絕。

| 與原生 Deep Agents 對照 | 結果 | 依據 |
| --- | --- | --- |
| 依相對路徑讀附檔 | 內容相同。原生保留檔頭並加行號，這裡另外列出附檔清單 | 已實測 |
| 其他 Agent 的技能與附檔 | 拒絕，不回傳內容，也不透露檔名 | 已實測封裝端 |
| 乾淨環境安裝，掛到兩個 Agent | 可執行，環境中沒有 Deep Agents | 已實測 |
| 圖片、分段讀取、執行腳本 | 不支援 | 未移植 |

## 選擇打包做法

先看要保留的行為，再看代價：

- **只改寫模型看到的內容**：打包成 Hook。
- **資料固定，需要時才取用**：打包成 Hook 加 Tool，例如 `skills()`。
- **狀態只屬於單次任務**：打包成 Hook 加 Tool，狀態放在對話紀錄，例如 `compaction()`。
- **重試或跳過單一工具**：把原本的 middleware 放進 Tool。
- **模型失敗時換備援模型**：把 middleware 放進註冊的模型。
- **需要暫停與恢復、委派、跨任務對話或圖狀態**：保留原 runtime，不建議移植。

| 做法 | 作者要改的程式 | 接收者要做的事 | 執行期依賴 | 額外模型呼叫 | 維護 |
| --- | --- | --- | --- | --- | --- |
| 直接打包資源，用 `skills()` | 加一個入口函式，技能檔不改 | 安裝套件、Worker 加 `--app`、提供模型 | `runtime` extra | 與原生相同，讀一份全文或附檔多一輪 | 技能改版要重新發佈，兩端一起更新 |
| middleware 放進 Tool | 每個工具各包一層 | 同上 | 另加提供該 middleware 的套件 | 無 | 升級該套件後重跑對照 |
| middleware 放進註冊的模型 | 寫一層模型包裝，每個模型各註冊一次 | 同上 | 另加提供該 middleware 的套件 | 重試與備援只在失敗時增加 | 同上 |
| Tool 內執行原 runtime | 寫委派 Tool。要恢復須自備 checkpointer | 同上，內層 Hook 另外掛 | 另加 Deep Agents | 實測案例由 2 次變成 4 次 | 兩個 runtime 各自升級與除錯 |
| 具名 adapter `from_middleware()` | 不改 middleware | 自行呼叫 Dispatcher，**不能**掛到 `agent.profile()` | 鎖定 Deep Agents 0.7.53 | 無 | 使用內部函式，每次升級都要重跑對照 |

呼叫次數來自[技能實驗](skills-experiment.md)與 [wrap 實驗](wrap-experiment.md)，模型是固定腳本。沒有量測真實 token、延遲與維護工時。哪些能力需要附帶服務，見[移植盤點](portability-inventory.md)。

### 維護成本量測

以一次實際升級量測：Deep Agents 0.7.53 升到 0.7.58，LangChain 1.7.0 升到 1.7.1，`langchain-core` 1.9.5 升到 1.9.8，`langchain-anthropic` 1.9.1 升到 1.9.3。升級只在副本進行，本專案的版本沒有改變。

| 做法 | 接合程式（非空白行） | 升級時要改的程式 |
| --- | --- | --- |
| 直接打包資源 | 11 行，整個套件入口 | 0 |
| `compaction()` 與 `todos()` | 不使用 Deep Agents | 0 |
| middleware 放進 Tool | 共用 11 行，每個工具再加約 9 行 | 0 |
| middleware 放進註冊的模型 | 共用 25 行，每個模型再加約 3 行 | 0 |
| 具名 adapter 與本機 Deep Agents | 約 560 行 | 1 個檔案，2 個版本號 |

- 不改任何程式就跑完整測試，出現 71 筆失敗（含子測試）。全部來自 adapter 與本機 Deep Agents 的版本檢查，它會先拒絕未驗證的版本。
- 改完上述 2 個版本號，以及測試中的 1 個版本號後，完整測試通過，沒有發現行為差異。
- 這是同一個次版本內的一次升級，不能推論大版本也一樣。維護工時沒有量測。

## 重跑

```sh
uv sync --locked --extra runtime --extra deepagents --extra temporal
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_capabilities test_packaged_harness
# 完整流程：先啟動服務並載入 dev.env
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_skills_runtime
```

[`combine()`](../src/agent_hook_framework/capabilities.py) · [Skills 能力](../src/agent_hook_framework/skills.py) · [封裝測試](../tests/test_capabilities.py) · [完整流程測試](../tests/test_skills_runtime.py)
