# 只靠自訂 Tool 保留能力

平台的 Hook 不能拒絕呼叫、改寫結果或修改提示詞時，可以把檢查、遮蔽與[技能目錄](#把技能目錄放進-tool-說明)放進自己的 Tool。做法只需要平台允許註冊自訂 Tool，規則與 [`portable_hooks`](portable-hooks.md) 的 Hook 相同。何時該用這種做法，見[能力相容性矩陣](platform-hooks.md#能力相容性矩陣)。

結果來自本機測試與腳本模型，不代表已在正式平台驗證。

## 使用

`agent.profile()`：`@guard` 放在 `@agent.tool` 下面。

```python
from agent_hook_framework import agent
from portable_hooks.adapters.agent_profile import guard

RULES = [{"tool": "pay", "argument": "amount", "max": 100, "reason": "單筆上限是 100。"}]


@agent.tool("pay")
@guard("pay", rules=RULES)
def pay(amount: int, email: str) -> str:
    """Pay an amount and send the receipt."""
    return f"Paid {amount}, receipt sent to {email}"
```

LangChain：

```python
from portable_hooks.adapters.langchain import guarded_tool

pay_tool = guarded_tool(pay_function, "pay", rules=RULES)  # 沒有加裝飾器的函式
assistant = create_agent(model, tools=[pay_tool])
```

| 設定 | 說明 |
| --- | --- |
| 名稱 | 只套用規則中 `tool` 相同的項目，所以多個 Tool 可以共用一份清單 |
| `rules` | 格式與 `ToolRulesHook` 相同。省略時只遮蔽 |
| `kinds`、`patterns` | 格式與 `RedactHook` 相同。省略時遮蔽全部內建種類。設成 `kinds=()` 且沒有 `patterns` 時不遮蔽 |

有設定值的 Tool（dataclass）把 `@guard` 放在 `__call__` 上。

## 行為

- 檢查的是 Tool 真正收到的參數，包含 Hook 改寫後的值與函式的預設值。違反規則時，函式不會執行，模型收到原因。
- 遮蔽涵蓋回傳值與錯誤。錯誤只改寫含個資的部分，包括訊息、參數、附註、純資料的屬性，以及它引用的其他錯誤，並移除當時的 traceback，因為裡面的變數仍有原文。整個錯誤都沒有個資時，不做任何修改。
- 改寫後通常仍是同一個錯誤物件，類型與沒有個資的內容都不變，所以依這些內容判斷的重試次數不變。重試條件若看的是個資原文或 traceback，結果可能改變。
- `ExceptionGroup` 維持原本的類型，只換掉不允許改寫的成員。標題含個資或有成員要換掉時，會改用一個新的群組物件。
- LangChain 接受的內容區塊（例如 `text`、`image`）維持區塊格式，裡面的日期、金額與二進位資料也不變。其他無法轉成 JSON 的結果，LangChain 本來就會轉成文字，遮蔽的是那份文字。
- 有兩種類別會換掉類型：
  - 從物件產生訊息的類別（例如直接顯示 HTTP 回應），改用同名的子類別。`isinstance` 仍成立，但 `type(error) is ...` 不成立。
  - 不允許改寫的類別（例如 Pydantic 的 `ValidationError`），含個資時換成 `ToolCrashed`，並仍屬於 Python 內建的上層類型，例如 `ValueError`。`agent.ToolError`、`ToolNotRun` 與 `ToolException` 則維持同類。依原本類別或屬性判斷的重試可能改變。
- 建立後再修改傳入的 `rules`、`kinds` 或 `patterns`，不會影響已建立的 Tool。
- 名稱沒有對應的規則、規則的參數不存在、裝飾器順序錯誤，或 Tool 以 `yield` 逐筆回傳時，載入時就會報錯。

## 快取放在哪裡

快取 Hook 若在檢查前直接回應，Tool 不會執行，裡面的檢查也不會執行。請把快取放進受保護的 Tool 內：

```python
@agent.tool("read_report", idempotent=True)
@guard("read_report", rules=[{"tool": "read_report", "argument": "region", "one_of": ["north"]}])
def read_report(region: str) -> str:
    """Read the report of a region."""
    return CACHE.get(region) or load_report(region)  # 檢查通過才會執行到這裡
```

規則只看參數，不知道使用者是誰。依身分授權時，仍要由 Tool 或後端用可信的身分檢查。

## 把技能目錄放進 Tool 說明

[`skills()`](portable-hooks.md#技能按需讀取) 把技能目錄放在提示詞，平台不允許修改提示詞時會拒絕啟用，不會自動改用其他做法。這時可以改用 `skills_tool()`，目錄會放在 `read_skill` 的說明裡，不需要掛載 Hook。

```python
from agent_hook_framework import agent
from portable_hooks.adapters.agent_profile import skills_tool

assistant = agent.profile(tools=[skills_tool("skills", only=["order_summary"])])
```

LangChain 從 `portable_hooks.adapters.langchain` 匯入同名函式，放進 `create_agent(model, tools=[skills_tool("skills")])`。安裝方式與[技能按需讀取](portable-hooks.md#技能按需讀取)相同。`agent.profile()` 的 Worker 只需加上 `--app portable_hooks.adapters.agent_profile`。

- 說明只列出開放的技能名稱與簡述，正文在模型呼叫後才送出。讀取規則與 `skills()` 相同，未開放的技能無法讀取。
- 每個 Agent 的目錄與技能內容互不影響。`agent.profile()` 會隨任務保存技能內容。LangChain 只放在 Tool 物件裡，重新啟動後由應用程式重新建立。
- 與 `skills()` 擇一使用。同時使用時兩個 Tool 同名，會報錯。
- 只測過模型收到的內容與讀取結果。真實模型看 Tool 說明時，是否同樣會主動讀取技能，由 [#18](https://github.com/oachan/agent-hook-framework/issues/18) 評估。

## 限制

- 只保護有加上這層的 Tool，管不到平台內建工具。
- 不遮蔽使用者輸入、模型的回覆，以及模型寫進呼叫的參數。這些內容會照原樣保存，要改寫它們仍需要 Hook。
- 參數型別不符等執行前的錯誤由框架產生，不經過這層。
- 錯誤裡含個資的 tuple 會變成清單，含有物件的容器可能變成文字。自我參照的清單或巢狀過深的錯誤，即使沒有個資也會換成 `ToolCrashed`。
- 錯誤的屬性是物件時（例如 HTTP 回應），物件會原樣保留，讓重試規則讀取，內容不檢查。錯誤類別若保留了資料卻不顯示在訊息、參數或屬性裡，也檢查不到，只有 Pydantic 的錯誤會另外檢查。Tool 自行寫出的日誌同樣不檢查。
- 在 `except` 區塊裡呼叫 Tool 時，Python 會把呼叫端正在處理的錯誤接到 Tool 的錯誤後面。那個錯誤不屬於 Tool，不會遮蔽。
- 錯誤是直接改寫的。快取的錯誤、已完成的 Task 所保存的錯誤，或多個 Tool 共用的錯誤，其他使用者看到的也是改寫後的內容。
- 錯誤再次拋出後會有新的 traceback，裡面的變數可能有 Tool 的輸入。會收集區域變數的追蹤服務要另外設定。
- 無法以 UTF-8 解讀的二進位資料不檢查，錯誤屬性裡的二進位資料（例如 `UnicodeDecodeError.object`）與 `asyncio.CancelledError` 也不檢查。
- LangGraph 的 `interrupt()` 會把內容原樣交給接收者，不遮蔽。
- 個資格式與遮蔽範圍的限制和 [`RedactHook`](portable-hooks.md#行為與限制) 相同。
- LangChain 只遮蔽訊息正文。`artifact`、附加欄位與 `Command` 更新的其他狀態欄位都保持原樣。
- LangChain 的 `guarded_tool()` 只接受函式，不接受已經建立的 Tool。
- LangChain 的 `guarded_tool()` 看不到對話，所以 Tool 交回的模型回覆一律遮蔽。推理內容若含個資，改寫後簽章可能失效。需要原樣交回對話中既有的回覆時，改用 `RedactMiddleware`。
- 少見的遮蔽問題列在 [#43](https://github.com/oachan/agent-hook-framework/issues/43)。

與 `ToolRulesHook` 的差異：Hook 看到模型原本寫的參數，沒有提供或型別不對就拒絕。Tool 內的檢查看到框架轉換型別並補上預設值之後的參數，值符合規則就會執行。例如 `amount: int` 收到 `"50"` 時，只用 Tool 內的檢查會執行，同時掛上 `ToolRulesHook` 則會拒絕。

## 重跑

[啟動服務並載入 `dev.env`](development.md#執行測試) 後：

```sh
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_guards test_guards_runtime test_portable_skills_runtime
```

`test_guards` 不需要服務。只在 Python 3.12 測過，3.11 尚未驗證。
