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

核心函式可以單獨試用，不需要服務或其他套件：

```sh
PYTHONPATH=packages/portable_hooks/src python3 -c 'from portable_hooks import redact; print(redact("請寄到 bob@example.com"))'
# 請寄到 [REDACTED_EMAIL]
```

## 缺少權限時拒絕啟用

只能觀察的平台會忽略 Hook 的回傳值，遮蔽與拒絕因此失效，卻不會報錯。所以每項能力都列出需要的[權限](../packages/portable_hooks/src/portable_hooks/needs.py)，接合層在建立 Hook 時檢查，缺少任何一項就拋出 `NotSupported`。

## 探測平台能力

[`probe.py`](../packages/portable_hooks/src/portable_hooks/probe.py) 用合成暗語分辨平台的 Hook 可以讀什麼、改什麼、能不能擋：

1. 提供一個無害的工具，回傳 `probe.tool_result(text)`。
2. 用 `probe.SYSTEM_PROMPT` 與 `probe.TASK` 執行一次任務，各掛點把收到的內容交給 `probe.rewrite(內容, 掛點名稱)`，再回傳結果。
3. 再執行一次，在工具執行前以 `probe.REFUSAL` 為原因拒絕呼叫。
4. 把觀察到的內容交給 `probe.judge()`，結果分成可用（`offered`）、不可用（`denied`）與無法確認（`unconfirmed`）。

`offered` 可以直接當成接合層的權限清單。模型沒有照任務回答時，結果是「無法確認」，不會當成可用。探測對話只有七則訊息，平台若只顯示更長的一段最近對話，探測不出來，要直接向平台組確認。

`probe.shape()` 只留下欄位名稱與型別，可用來回報平台實際傳來的格式，分享前仍要看過一次。在正式平台執行前，要先取得平台組同意。

`agent.profile()` 的完整範例在 [`portable_hooks_app.py`](../tests/portable_hooks_app.py)。

## 行為與限制

JSON 格式的文字會先解析再遮蔽，結果仍是有效的 JSON，但空白排版可能改變。訊息作者名稱含有個資時會移除。

`agent.profile()` 與 LangChain 上，模型收到的內容和工具執行次數相同。已知差異：

- `agent.profile()` 的工具結果先遮蔽再保存，但任務原文仍以原樣保存。LangChain 的紀錄取決於 checkpointer。
- 動態提示詞的 `model` 條件，在 `agent.profile()` 比對註冊名稱（例如 `default`），在 LangChain 比對供應商的模型名稱。兩邊名稱不同時，要各自設定。

與 LangChain 內建 middleware 的差異：

- `PIIMiddleware` 抓不到緊接在中文後面的 Email，這裡可以。它也支援 IP、網址與 MAC 位址，這裡要自己加規則。
- `ContextEditingMiddleware` 的清除結果相同。token 估算方式不同，所以觸發的時間點可能不同。這裡沒有提供清除工具參數與最少清除量。

使用時請注意：

- 遮蔽只認得固定格式，抓不到姓名與地址，也不處理 system prompt、圖片與檔案的內容，以及模型的推理內容。不能當成唯一的個資保護。
- 模型看不到遮蔽前的內容，所以無法把原始 Email 或卡號填進工具參數。
- `ToolRulesHook` 檢查的是當下的參數，要放在會修改參數的 Hook 後面，否則改寫後的參數不會再檢查。規則裡的參數沒有提供或型別不對時，一律拒絕。
- Hook 出錯時，平台可能選擇放行。權限仍要由工具或後端把關。
- token 數由文字估算，不含圖片、system prompt 與工具定義。

## 重跑驗證

核心邏輯與模擬平台的測試不需要服務：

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
