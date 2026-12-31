# 不綁平台的 Hook 能力

平台目前只提供 Hook，介面還沒有定案。[`portable_hooks`](../packages/portable_hooks) 把常用 middleware 的核心邏輯寫成只收純資料的函式，各平台再用一層薄的接合層轉換格式。換平台時只需要改接合層。

目前有 `agent.profile()` 與 LangChain 的接合層，用來對照行為。正式平台的接合層要等平台介面確認後才寫，因此以下結果都不代表已在正式平台驗證。

## 四項能力

| 能力 | 做什麼 | `agent.profile()` | LangChain | 平台必須允許 |
| --- | --- | --- | --- | --- |
| 個資遮蔽 | 遮蔽 Email、信用卡號、台灣身分證字號與手機號碼，可另加規則 | `RedactHook` | `RedactMiddleware` | 讀取並修改完整對話與工具結果 |
| 清除舊工具結果 | 對話太長時，把較舊的工具結果換成 `[cleared]` | `ClearResultsHook` | `ClearResultsMiddleware` | 讀取完整對話並修改訊息 |
| 工具呼叫檢查 | 限制參數的上下限或可用值，或封鎖工具 | `ToolRulesHook` | `ToolRulesMiddleware` | 讀取工具呼叫並在執行前拒絕 |
| 動態提示詞 | 依模型、可用工具或工具結果數量加入提示詞 | `PromptHook` | `PromptMiddleware` | 修改 system prompt，以及讀取條件用到的內容 |

```python
from agent_hook_framework import agent
from portable_hooks.adapters.agent_profile import PromptHook, RedactHook, ToolRulesHook

assistant = agent.profile(
    tools=["pay"],
    hooks=[
        RedactHook(patterns={"employee": r"EMP-\d+"}),
        PromptHook([{"text": "付款前先向使用者確認。", "tool": "pay"}]),
        ToolRulesHook([{"tool": "pay", "argument": "amount", "max": 100, "reason": "單筆上限是 100。"}]),
    ],
)
```

同一份設定也可以用在 LangChain：

```python
from langchain.agents import create_agent
from portable_hooks.adapters.langchain import PromptMiddleware, RedactMiddleware, ToolRulesMiddleware

assistant = create_agent(
    model, tools=[pay],
    middleware=[
        RedactMiddleware(patterns={"employee": r"EMP-\d+"}),
        PromptMiddleware([{"text": "付款前先向使用者確認。", "tool": "pay"}]),
        ToolRulesMiddleware([{"tool": "pay", "argument": "amount", "max": 100, "reason": "單筆上限是 100。"}]),
    ],
)
```

使用 `agent.profile()` 前先安裝套件，並讓 Worker 載入接合層：

```sh
uv pip install -e packages/portable_hooks
uv run --no-sync python -m agent_hook_framework.worker --app 你的模組 --app portable_hooks.adapters.agent_profile
```

核心函式可以單獨試用，只需要 Python 3.11 以上：

```sh
PYTHONPATH=packages/portable_hooks/src python3 -c 'from portable_hooks import redact; print(redact("請寄到 bob@example.com"))'
# 請寄到 [REDACTED_EMAIL]
```

## 缺少權限時拒絕啟用

只能觀察的平台會忽略 Hook 的回傳值，遮蔽與拒絕因此失效，卻不會報錯。所以每項能力都列出需要的[權限](../packages/portable_hooks/src/portable_hooks/needs.py)，`agent.profile()` 的接合層在建立 Hook 時檢查，缺少任何一項就拋出 `NotSupported`。LangChain 開放全部權限，不需要檢查。

權限清單目前由人工確認。清單填錯時不會報錯，個資可能未遮蔽就送到模型，被拒絕的工具也可能照常執行。

- 向平台組確認，並用合成資料實際跑一次，看模型與工具真正收到的內容。Hook 有回傳值、平台沒有報錯，或模型自己的回答，都不能證明修改有效。
- 修改訊息的權限要涵蓋整段對話，包括使用者訊息、模型回覆、歷史中的工具參數與工具結果，也要能修改更早的訊息。
- 拒絕的權限要確認工具沒有執行，而且模型收到了原因。
- 無法確認的權限不要列入。

自動探測平台權限的工具會另外處理，不在這個版本內。

## 行為與限制

遮蔽時的處理方式：

- JSON 格式的文字會先解析再遮蔽，結果仍是有效的 JSON，但空白排版可能改變。重複的欄位都會檢查，遮蔽後以 `#2` 這類編號區分。
- 數字依完整的位數比對，`4111111111111111.0` 這類整數值的浮點數也算。開頭的 0 已經遺失的手機號碼（例如 `912345678`）認不出來。
- Email 緊接在反斜線後面，而且帳號開頭剛好像跳脫字樣時，會留下那幾個字元，其餘照常遮蔽。例如 `CORP\nancy@example.com` 留下 `n`，`CORP\u123456@example.com` 留下 `u1234`。
- 相鄰的文字區塊會當成同一段文字檢查，只合併個資跨過的那幾塊。合起來剛好是一份 JSON 時，則整份合併。合併時清單欄位會接起來，其他同名欄位保留最後一個值。相連的個資可能只留下一個標記。中間隔著圖片等其他內容時不會合併，因此抓不到。
- 工具名稱，以及配對呼叫與結果的識別，都保持原樣。訊息作者名稱含有個資時會移除。

`agent.profile()` 與 LangChain 上，模型收到的內容和工具執行次數相同。已知差異：

- `agent.profile()` 會把工具結果轉成文字，所以其中的圖片資料也會檢查。LangChain 的圖片區塊保持原樣。
- `agent.profile()` 保存的紀錄中，只有工具結果是遮蔽後的內容。任務原文，以及模型回覆和其中的工具參數，都以原樣保存。LangChain 的工具結果同樣在遮蔽後才存入狀態，包括單筆訊息、`Command`，以及兩者組成的清單。
- LangChain 的 `Command` 會遮蔽 `messages` 裡每則訊息的正文，以及用 `Send` 交給其他節點的 `messages` 與訊息物件。訊息維持原本的格式。工具內的 Agent 以 `Command.PARENT` 交接時也一樣。其他狀態欄位與控制資訊保持原樣。
- 動態提示詞的 `model` 條件，在 `agent.profile()` 比對註冊名稱（例如 `default`），在 LangChain 比對供應商的模型名稱。兩邊名稱不同時，要各自設定。LangChain 的模型沒有提供名稱時會拋出 `NotSupported`。

與 LangChain 內建 middleware 的差異：

- `PIIMiddleware` 抓不到緊接在中文後面的 Email，這裡可以。它也支援 IP、網址與 MAC 位址，這裡要自己加規則。
- `ContextEditingMiddleware` 的清除結果相同。token 估算方式不同，所以觸發的時間點可能不同。這裡沒有提供清除工具參數與最少清除量。

**存入狀態的內容只保證遮蔽訊息正文**，也就是工具結果的 `content`。以下內容可能以原文存入 LangChain 的狀態，附加欄位還可能送到模型。工具作者不能把個資放在這些地方：

- `artifact`、`response_metadata`、`additional_kwargs`，以及自行加在訊息上的欄位。
- 正文裡的圖片、檔案內容與推理區塊。
- 使用者訊息與模型回覆。它們在狀態中是原文，送給模型時才遮蔽。`ToolStrategy` 的結構化輸出也是模型回覆，雖然 LangChain 會把它存成一則工具訊息。
- `Command` 更新的其他狀態欄位，以及直接放在 `Send` 清單裡的字典。
- 模型供應商定義的區塊（例如 `text`、`tool_result`，但不含 `document` 與 `search_result`）中的識別欄位，例如 `id` 與 `tool_call_id`，以及供應商產生的簽章。其他類型的區塊當成一般資料，所有欄位都會遮蔽。
- 正文區塊裡不是 JSON 資料的 Python 物件，例如 bytes、`Decimal` 與 `Enum`。整份正文是物件時，會先轉成文字再遮蔽。

工具需要回傳個資時，請放在正文，或只放查詢用的代號，讓程式另外取得資料。

使用時請注意：

- 遮蔽只認得固定格式，抓不到姓名與地址，也不處理 system prompt、圖片與檔案的內容，以及模型的推理內容。不能當成唯一的個資保護。
- 模型看不到遮蔽前的內容，所以無法把原始 Email 或卡號填進工具參數。
- `ToolRulesHook` 檢查的是當下的參數，要放在會修改參數的 Hook 後面，否則改寫後的參數不會再檢查。規則裡的參數沒有提供或型別不對時，一律拒絕。`one_of` 只接受文字、數字、布林與 `None`，型別也要相同，例如 `1` 不等於 `1.0`。
- Hook 出錯時，平台可能選擇放行。權限仍要由工具或後端把關。
- token 數由文字、結構化內容與工具參數估算，不含圖片、錄音、檔案、推理內容、system prompt 與工具定義。是否計入由區塊的類型決定，沒有標示類型的圖片會當成結構化內容計入。
- 只有能確認對應到單一呼叫的工具結果才會清除。識別是空的、找不到呼叫，或在同一輪重複時，結果會保留。不同輪可以使用相同的識別。

## 重跑驗證

核心邏輯與模擬平台的測試不需要服務。Python 需要 3.11 以上，系統的 `python3` 較舊時改用 `uv run --no-project --python 3.11 python`：

```sh
PYTHONPATH=tests python3 -m unittest -v test_portable_hooks
```

兩個環境的對照需要 Docker：

```sh
docker compose up -d
uv sync --locked --extra runtime --extra deepagents --extra temporal --extra mcp
set -a; . ./dev.env; set +a
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_portable_hooks_runtime
```

模型是腳本替身，資料都是合成的。

## 新增平台

1. 依[上面的方式](#缺少權限時拒絕啟用)確認平台的權限清單。
2. 在 `adapters/` 新增一個模組，把平台格式轉成核心函式的參數，再把結果轉回去。規則留在核心。
3. 建立 Hook 時用 `needs.require()` 檢查權限。
4. 用同一組任務，對照模型收到的內容與工具執行次數。
