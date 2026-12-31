# 不綁平台的 Hook 能力

平台目前只提供 Hook，介面還沒有定案。[`portable_hooks`](../packages/portable_hooks) 把常用 middleware 的核心邏輯寫成只收純資料的函式，各平台再用一層薄的接合層轉換格式。換平台時只需要改接合層。

目前有 `agent.profile()` 與 LangChain 的接合層，用來對照行為。正式平台的接合層要等平台介面確認後才寫，因此以下結果都不代表已在正式平台驗證。

## 五項能力

| 能力 | 做什麼 | `agent.profile()` | LangChain | 平台必須允許 |
| --- | --- | --- | --- | --- |
| 個資遮蔽 | 遮蔽 Email、信用卡號、台灣身分證字號與手機號碼，可另加規則 | `RedactHook` | `RedactMiddleware` | 讀取並修改完整對話與工具結果 |
| 清除舊工具結果 | 對話太長時，把較舊的工具結果換成 `[cleared]` | `ClearResultsHook` | `ClearResultsMiddleware` | 讀取完整對話並修改訊息 |
| 工具呼叫檢查 | 限制參數的上下限或可用值，或封鎖工具 | `ToolRulesHook` | `ToolRulesMiddleware` | 讀取工具呼叫並在執行前拒絕 |
| 動態提示詞 | 依模型、可用工具或工具結果數量加入提示詞 | `PromptHook` | `PromptMiddleware` | 修改 system prompt，以及讀取條件用到的內容 |
| 技能按需讀取 | 提示詞只放技能名稱與簡述，模型需要時才用 `read_skill` 讀全文 | `skills()` | `SkillsMiddleware` | 修改 system prompt，以及註冊自訂 Tool |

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

## 技能按需讀取

兩個框架使用同一個技能目錄與允許清單，掛載一次就同時得到目錄與 `read_skill`：

```python
from agent_hook_framework import agent
from portable_hooks.adapters.agent_profile import skills

assistant = agent.profile(**skills("skills", only=["order_summary"]))
```

```python
from langchain.agents import create_agent
from portable_hooks.adapters.langchain import SkillsMiddleware

assistant = create_agent(model, middleware=[SkillsMiddleware("skills", only=["order_summary"])])
```

`agent.profile()` 還要加自己的 Hook 或 Tool 時，用 [`combine()`](capability-packaging.md#使用)。原本的 `agent_hook_framework.skills.skills()` 用法不變，差別是這裡會先檢查平台權限。

| 共用的部分 | 由框架提供 |
| --- | --- |
| 載入 `SKILL.md` 與附檔、允許清單 | 註冊 Tool，並把說明與參數格式交給模型 |
| 目錄文字、讀取結果、拒絕的原因 | 把目錄放進每次請求的 system prompt |
| 需要哪些權限 | 檢查參數格式，並把拒絕轉成錯誤狀態的工具結果 |

共用的部分在 [`agent_hook_framework.skills`](../src/agent_hook_framework/skills.py)，沒有複製到 `portable_hooks`。因此這項能力需要安裝本專案的基本套件，但不需要 Temporal、PostgreSQL 或它們的設定。讀取 `SKILL.md` 需要 PyYAML。在 LangChain 使用時安裝 `portable-hooks[langchain-skills]`，兩個套件都要先自行建置，做法見[乾淨環境的例子](capability-packaging.md)。

兩端的請求內容、可用工具、讀取次數與結果相同，已知差異如下：

- 模型多給了不存在的參數時，`agent.profile()` 會拒絕，LangChain 會忽略多出的參數並照常讀取。
- 參數缺漏或型別錯誤時，兩端都會回報錯誤，但文字不同。
- 已有同名的 `read_skill` 時，`agent.profile()` 在建立時拒絕，LangChain 要到第一次呼叫模型前才會報錯。

提示詞與 Tool 缺一不可。平台不能修改提示詞或不能註冊 Tool 時，建立階段就會拋出 `NotSupported`，兩者都不會加入。

## 缺少權限時拒絕啟用

只能觀察的平台會忽略 Hook 的回傳值，遮蔽與拒絕因此失效，卻不會報錯。所以每項能力都列出需要的[權限](../packages/portable_hooks/src/portable_hooks/needs.py)，`agent.profile()` 的接合層在建立時檢查，缺少任何一項就拋出 `NotSupported`。LangChain 開放全部權限，只有技能按需讀取會檢查，用來驗證缺少條件時的行為。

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
- 相鄰的文字區塊會當成同一段文字檢查，只合併個資跨過的那幾塊。合起來剛好是一份 JSON 時，則整份合併。相連的個資可能只留下一個標記。中間隔著圖片等其他內容時不會合併，因此抓不到。
- 工具名稱，以及配對呼叫與結果的識別，都保持原樣。訊息作者名稱含有個資時會移除。

`agent.profile()` 與 LangChain 上，模型收到的內容和工具執行次數相同。已知差異：

- `agent.profile()` 會把工具結果轉成文字，所以其中的圖片資料也會檢查。LangChain 的圖片區塊保持原樣。
- `agent.profile()` 保存的紀錄中，只有工具結果是遮蔽後的內容。任務原文，以及模型回覆和其中的工具參數，都以原樣保存。LangChain 的工具結果同樣在遮蔽後才存入狀態。工具以 `Command` 更新的其他狀態欄位不會遮蔽。
- 動態提示詞的 `model` 條件，在 `agent.profile()` 比對註冊名稱（例如 `default`），在 LangChain 比對供應商的模型名稱。兩邊名稱不同時，要各自設定。LangChain 的模型沒有提供名稱時會拋出 `NotSupported`。

與 LangChain 內建 middleware 的差異：

- `PIIMiddleware` 抓不到緊接在中文後面的 Email，這裡可以。它也支援 IP、網址與 MAC 位址，這裡要自己加規則。
- `ContextEditingMiddleware` 的清除結果相同。token 估算方式不同，所以觸發的時間點可能不同。這裡沒有提供清除工具參數與最少清除量。

使用時請注意：

- 遮蔽只認得固定格式，抓不到姓名與地址，也不處理 system prompt、圖片與檔案的內容，以及模型的推理內容。不能當成唯一的個資保護。
- 模型看不到遮蔽前的內容，所以無法把原始 Email 或卡號填進工具參數。
- `ToolRulesHook` 檢查的是當下的參數，要放在會修改參數的 Hook 後面，否則改寫後的參數不會再檢查。規則裡的參數沒有提供或型別不對時，一律拒絕。`one_of` 只接受文字、數字、布林與 `None`，型別也要相同，例如 `1` 不等於 `1.0`。
- Hook 出錯時，平台可能選擇放行。權限仍要由工具或後端把關。
- token 數由文字與結構化內容估算，不含圖片、推理內容、system prompt 與工具定義。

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
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_portable_hooks_runtime test_portable_skills_runtime
```

模型是腳本替身，資料都是合成的。技能按需讀取只在 Python 3.12 測過，3.11 尚未驗證。

## 新增平台

1. 依[上面的方式](#缺少權限時拒絕啟用)確認平台的權限清單。
2. 在 `adapters/` 新增一個模組，把平台格式轉成核心函式的參數，再把結果轉回去。規則留在核心。
3. 建立能力時用 `needs.require()` 檢查權限。
4. 用同一組任務，對照模型收到的內容與工具執行次數。
