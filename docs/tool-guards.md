# 在 Tool 內檢查與遮蔽

平台的 Hook 不能拒絕呼叫或改寫結果時，可以把檢查與遮蔽放進自己的 Tool。做法只需要平台允許註冊自訂 Tool，規則與 [`portable_hooks`](portable-hooks.md) 的 Hook 相同。何時該用這種做法，見[能力相容性矩陣](platform-hooks.md#能力相容性矩陣)。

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
- 遮蔽涵蓋回傳值與錯誤訊息。錯誤訊息含個資時會換成遮蔽後的錯誤，不附原本的錯誤。`agent.profile()` 保存的錯誤紀錄因此也沒有原文。
- `agent.ToolError` 與 `ToolNotRun` 會保留類型，不影響重試的判斷。其他含個資的錯誤會變成 `ToolCrashed`，訊息中保留原本的類型名稱。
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

## 限制

- 只保護有加上這層的 Tool，管不到平台內建工具。
- 不遮蔽使用者輸入、模型的回覆，以及模型寫進呼叫的參數。這些內容會照原樣保存，要改寫它們仍需要 Hook。
- 參數型別不符等執行前的錯誤由框架產生，不經過這層。
- 只檢查錯誤的訊息文字。訊息沒有個資時會保留原本的錯誤，附在它後面的其他錯誤不會檢查。
- 個資格式與遮蔽範圍的限制和 [`RedactHook`](portable-hooks.md#行為與限制) 相同。
- LangChain 的 `guarded_tool()` 只接受函式，不接受已經建立的 Tool。

與 `ToolRulesHook` 的差異：Hook 看到模型原本寫的參數，沒有提供就拒絕。Tool 內的檢查看到轉換型別並補上預設值之後的參數，值符合規則就會執行。

## 重跑

[啟動服務並載入 `dev.env`](development.md#執行測試) 後：

```sh
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_guards test_guards_runtime
```

`test_guards` 不需要服務。只在 Python 3.12 測過，3.11 尚未驗證。
