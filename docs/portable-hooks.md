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

只能觀察的平台會忽略 Hook 的回傳值，遮蔽與拒絕因此失效，卻不會報錯。所以每項能力都列出需要的[權限](../packages/portable_hooks/src/portable_hooks/needs.py)，接合層在建立 Hook 時檢查，缺少任何一項就拋出 `NotSupported`。

## 探測平台能力

[`probe.py`](../packages/portable_hooks/src/portable_hooks/probe.py) 用合成暗語分辨平台的 Hook 可以讀什麼、改什麼、能不能擋：

1. 註冊名為 `probe.TOOL` 的無害工具，記下每次收到的參數，並回傳 `probe.tool_result(text)`。
2. 用 `probe.SYSTEM_PROMPT` 與 `probe.TASK` 執行一次任務。各掛點把收到的內容交給 `probe.rewrite(內容, 掛點)`，再回傳結果。模型呼叫前，assistant 訊息的掛點用 `before_model.assistant`，其他內容用 `before_model`。
3. 再執行一次，在工具執行前以 `probe.REFUSAL` 為原因拒絕每次呼叫，並依序記下每次的 `id`、`tool` 與 `arguments`。兩次執行都只記錄 `probe.TOOL` 的呼叫。原因要原樣回傳，不加其他文字。
4. 把觀察到的內容填進 `probe.Observations`，交給 `probe.judge()`。

| 結果 | 意思 |
| --- | --- |
| `offered` | 有完整證據，可以直接當成接合層的權限清單 |
| `denied` | 有證據顯示平台沒有提供，或只提供一部分 |
| `unconfirmed` | 沒有觀察到，或證據不完整。不能當成可用 |

- 能否修改，要看模型與工具實際收到的內容，所以需要測試模型或平台的請求紀錄。模型自己的回答不算證據。拿不到這些紀錄時，修改權限會是 `unconfirmed`。
- 修改訊息的權限會分別檢查使用者訊息、assistant 文字、歷史中的工具參數與工具結果，少一項就不算。模型的推理內容有簽章，不能修改，所以不列入。
- 紀錄必須與這段固定對話完全相符：一則任務，接著每次回覆只呼叫一次 `probe.TOOL`，參數只有 `text`，每次呼叫有自己的 `id` 與剛好一個結果。Hook、工具與模型三方的呼叫也要一致。
- 有不相符的地方時，依賴那份紀錄的權限都是 `unconfirmed`，例如平台中途加入使用者訊息、模型同時呼叫多次，或同一次呼叫執行兩次。可以重跑一次，仍相同就直接向平台組確認。
- 可以接受的差異只有 system 訊息、任務與提示詞前後的文字，以及回覆在暗語之後的文字。模型收到的文字比 Hook 看到的多時，不會給讀取歷史的權限。system 訊息不在這項比對內。
- Hook 的紀錄要在 `probe.rewrite` 之前留下。記到修改後的內容時，不會給讀取權限。
- 拒絕的權限要同時有三項證據：工具執行零次；Hook 拒絕的呼叫與模型發出的呼叫，`id` 和完整參數依序相同；每次呼叫的結果恰好是 `probe.REFUSAL`。平台若不提供呼叫的 `id`，或會在原因前後加字，結果是 `unconfirmed`，要直接向平台組確認。
- 有一種平台分不出來：Hook 只能修改新訊息，不能修改更早的訊息，但會把修改保存到歷史。它的紀錄和完整支援的平台相同，所以要直接向平台組確認能否修改更早的訊息。
- 比對 Hook 與模型看到的內容時，只看訊息文字，不包括附件等其他欄位。
- 探測對話在最後回答前只有七則訊息，平台若只顯示更長的一段最近對話，探測不出來，要直接向平台組確認。

`probe.shape()` 只留下欄位名稱與型別，可用來回報平台實際傳來的格式，分享前仍要看過一次。在正式平台執行前，要先取得平台組同意。

`agent.profile()` 的完整範例在 [`portable_hooks_app.py`](../tests/portable_hooks_app.py)。

## 行為與限制

遮蔽時的處理方式：

- JSON 格式的文字會先解析再遮蔽，結果仍是有效的 JSON，但空白排版可能改變。重複的欄位都會檢查，遮蔽後以 `#2` 這類編號區分。
- 數字依完整的位數比對，`4111111111111111.0` 這類整數值的浮點數也算。開頭的 0 已經遺失的手機號碼（例如 `912345678`）認不出來。
- 相鄰的文字區塊會當成同一段文字檢查，只合併個資跨過的那幾塊。合起來剛好是一份 JSON 時，則整份合併。相連的個資可能只留下一個標記。中間隔著圖片等其他內容時不會合併，因此抓不到。
- 工具名稱，以及配對呼叫與結果的識別，都保持原樣。訊息作者名稱含有個資時會移除。

`agent.profile()` 與 LangChain 上，模型收到的內容和工具執行次數相同。已知差異：

- `agent.profile()` 會把工具結果轉成文字，所以其中的圖片資料也會檢查。LangChain 的圖片區塊保持原樣。
- `agent.profile()` 保存的紀錄中，只有工具結果是遮蔽後的內容。任務原文，以及模型回覆和其中的工具參數，都以原樣保存。LangChain 的紀錄取決於 checkpointer。
- 動態提示詞的 `model` 條件，在 `agent.profile()` 比對註冊名稱（例如 `default`），在 LangChain 比對供應商的模型名稱。兩邊名稱不同時，要各自設定。

與 LangChain 內建 middleware 的差異：

- `PIIMiddleware` 抓不到緊接在中文後面的 Email，這裡可以。它也支援 IP、網址與 MAC 位址，這裡要自己加規則。
- `ContextEditingMiddleware` 的清除結果相同。token 估算方式不同，所以觸發的時間點可能不同。這裡沒有提供清除工具參數與最少清除量。

使用時請注意：

- 遮蔽只認得固定格式，抓不到姓名與地址，也不處理 system prompt、圖片與檔案的內容，以及模型的推理內容。不能當成唯一的個資保護。
- 模型看不到遮蔽前的內容，所以無法把原始 Email 或卡號填進工具參數。
- `ToolRulesHook` 檢查的是當下的參數，要放在會修改參數的 Hook 後面，否則改寫後的參數不會再檢查。規則裡的參數沒有提供或型別不對時，一律拒絕。`one_of` 只接受文字、數字、布林與 `None`，型別也要相同，例如 `1` 不等於 `1.0`。
- Hook 出錯時，平台可能選擇放行。權限仍要由工具或後端把關。
- token 數由文字估算，不含圖片、system prompt 與工具定義。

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

1. 用探測 Hook 取得平台的權限清單。
2. 在 `adapters/` 新增一個模組，把平台格式轉成核心函式的參數，再把結果轉回去。規則留在核心。
3. 建立 Hook 時用 `needs.require()` 檢查權限。
4. 用同一組任務，對照模型收到的內容與工具執行次數。
