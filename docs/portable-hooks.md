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
| 技能按需讀取 | 提示詞列出技能名稱與簡述，模型需要時才用 `read_skill` 讀取正文或附檔 | `skills()` | `SkillsMiddleware` | 修改 system prompt、讀取可用工具清單及註冊自訂 Tool |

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

兩個框架可以共用同一個本機技能目錄與 `only` 允許清單。每個 Agent 只需掛載一次，就會同時取得技能目錄與 `read_skill` 工具。

每個技能放在 `skills/<名稱>/SKILL.md`，檔頭包含 `name` 與 `description`。目錄格式及附檔用法見[技能使用說明](usage.md#按需載入)。

### 在 agent.profile() 使用

```python
from agent_hook_framework import agent
from portable_hooks.adapters.agent_profile import skills

assistant = agent.profile(**skills("skills", only=["order_summary"]))
```

使用前先依上方說明安裝接合層，並在 Worker 的指令加上 `--app agent_hook_framework.skills`，載入技能的 Hook 與 Tool。只使用其他四項能力時不必加，`read_skill` 這個名稱也不會被占用。還要加入其他 Hook 或 Tool 時，使用 [`combine()`](capability-packaging.md#使用)。

原有的 `agent_hook_framework.skills.skills()` 呼叫方式不變，從目錄載入時也適用下方的符號連結限制。從 `portable_hooks.adapters.agent_profile` 匯入的版本會另外檢查平台權限。

### 在 LangChain 使用

在專案根目錄，以已啟用的 Python 3.12 虛擬環境安裝：

```sh
uv pip install . './packages/portable_hooks[langchain-skills]'
```

如果要使用 wheel，請以同一版原始碼建置並一起安裝兩個套件：

```sh
uv build --wheel -o dist .
uv build --wheel -o dist packages/portable_hooks
uv pip install --find-links dist 'portable-hooks[langchain-skills]' dist/agent_hook_framework-*.whl
```

準備好支援工具呼叫的 `model` 後，加入 `SkillsMiddleware`：

```python
from langchain.agents import create_agent
from portable_hooks.adapters.langchain import SkillsMiddleware

assistant = create_agent(
    model,
    middleware=[SkillsMiddleware("skills", only=["order_summary"])],
)
```

這項能力使用 `agent-hook-framework` 基本套件的技能規則，從目錄讀取時需要 PyYAML。`langchain-skills` 已列入這些相依套件。單獨在 LangChain 使用時，不需要啟動 Temporal 或 PostgreSQL。

### 目錄與讀取範圍

- 省略 `only` 時開放整個目錄。指定 `only=["order_summary"]` 時，目錄與讀取工具都只開放這個技能。
- `only=[]` 時不加入技能目錄，`read_skill` 仍會註冊，但所有技能名稱都會被拒絕。要同時移除目錄與工具，請不要掛載這項能力。
- 初始請求只包含技能名稱、簡述與讀取指示。模型呼叫 `read_skill(name="order_summary")` 後，才會在工具結果中取得正文。讀取附檔時，另傳相對路徑，例如 `file="reference/codes.md"`。
- 未開放及不存在的技能都會回傳錯誤，並列出這個 Agent 可用的技能。
- 傳入的根目錄可以是符號連結，裡面的連結則不跟隨，避免一個技能帶入另一個技能或目錄外的內容。附檔是連結時會略過並記錄警告。要載入的技能子目錄或 `SKILL.md` 是連結時，會在建立時報錯；沒有列在 `only` 的不受影響。目前不檢查硬連結，會視為一般檔案。
- 建立能力時就會載入本機技能內容。按需讀取指的是正文送到模型的時機。請使用可信任的技能目錄，不要在正文或附檔放入機密。`agent.profile()` 會將技能內容隨任務存進 PostgreSQL。

### 共用規則與框架差異

| 共用的部分 | 由框架提供 |
| --- | --- |
| 載入 `SKILL.md` 與附檔、套用允許清單 | 註冊 Tool，並把說明與參數格式交給模型 |
| 產生目錄文字、讀取正文與附檔、提供拒絕原因 | 把目錄放進每次模型請求的 system prompt |
| 宣告必要權限 | 檢查工具參數，並把拒絕轉成錯誤狀態的工具結果 |

共用的讀取規則放在 [`agent_hook_framework.skills`](../src/agent_hook_framework/skills.py)。

使用相同合成技能與腳本模型測試時，兩端在一般讀取、拒絕及移除能力的情境下，模型收到的技能內容一致。已知差異如下：

- 模型多給未定義的參數時，`agent.profile()` 會拒絕，LangChain 會忽略多出的參數並照常讀取。
- 缺少必要參數或參數型別錯誤時，兩端都會回報錯誤，錯誤文字不同。
- 請避免自行註冊同名的 `read_skill`。`agent.profile()` 可能在註冊工具或建立 profile 時拒絕，LangChain 在本次測試中於第一次呼叫模型前拒絕。
- 如果原有 system prompt 已包含完全相同的技能目錄段落，`agent.profile()` 仍會附加目錄，LangChain 會略過重複段落。

平台必須允許修改 system prompt、讀取可用工具清單及註冊自訂 Tool。只能註冊 Tool 時，可改用[把目錄放進 Tool 說明的 `skills_tool()`](tool-guards.md#把技能目錄放進-tool-說明)。接合層會在建立能力時檢查人工確認的權限清單，缺少任何必要權限就拋出 `NotSupported`。權限清單需要由平台提供者確認，本版本不會自動探測。

## 缺少權限時拒絕啟用

只能觀察的平台可能忽略 Hook 的回傳值，讓遮蔽或拒絕失效，執行時也可能沒有錯誤。因此每項能力都列出需要的[平台權限](../packages/portable_hooks/src/portable_hooks/needs.py)。`agent.profile()` 接合層會在建立能力時檢查權限。LangChain 接合層目前只對技能按需讀取執行這項檢查。缺少必要權限時，接合層會拋出 `NotSupported`。

權限清單目前由人工確認。清單填錯時不會報錯，個資可能未遮蔽就送到模型，被拒絕的工具也可能照常執行。

- 向平台組確認，並用合成資料實際跑一次，看模型與工具真正收到的內容。Hook 有回傳值、平台沒有報錯，或模型自己的回答，都不能證明修改有效。
- 修改訊息的權限要涵蓋整段對話，包括使用者訊息、模型回覆、歷史中的工具參數與工具結果，也要能修改更早的訊息。
- 拒絕的權限要確認工具沒有執行，而且模型收到了原因。
- 無法確認的權限不要列入。

[`compaction()` 與 `todos()`](usage.md) 也可以從 `portable_hooks.adapters.agent_profile` 匯入，建立時會檢查權限。用法與回傳內容和 `agent_hook_framework.conversation` 的版本相同，Worker 仍要加上 `--app agent_hook_framework.conversation`。兩者都需要讀取完整對話、修改訊息及註冊自訂 Tool，`compaction()` 還需要讀取可用工具清單。直接從 `agent_hook_framework.conversation` 匯入時不檢查。

自動探測平台權限的工具會另外處理，不在這個版本內。

## 行為與限制

遮蔽時的處理方式：

- JSON 格式的文字會先解析再遮蔽，夾在其他文字中的 JSON 物件與清單也一樣。結果仍是有效的 JSON，但空白排版可能改變。重複的欄位都會檢查，遮蔽後以 `#2` 這類編號區分。JSON 裡的文字區塊當成一筆筆資料，不會合併，跨越兩筆的個資由第一筆留下標記。前一筆結尾的文字若剛好能接成同一個 Email 帳號，也會一起遮蔽。自己加的規則若不限長度（例如 `EMP-\d+`），跨到下一筆的後半段可能留下。自己加的規則若一次比對到多個欄位或值（例如名稱連同它的值），會直接取代那一段文字，這時 JSON 可能不再有效。
- 數字依完整的位數比對，`4111111111111111.0` 這類整數值的浮點數也算。帶小數的數字只套用自己加的規則。開頭的 0 已經遺失的手機號碼（例如 `912345678`）認不出來。
- Email 緊接在反斜線後面，而且帳號開頭剛好像跳脫字樣時，會留下那幾個字元，其餘照常遮蔽。例如 `CORP\nancy@example.com` 留下 `n`，`CORP\u123456@example.com` 留下 `u1234`。
- 相鄰的文字區塊會當成同一段文字檢查，只合併個資跨過的那幾塊。合起來剛好是一份 JSON 時，則整份合併。合併時清單欄位會接起來，其他同名欄位保留最後一個值。相連的個資可能只留下一個標記。中間隔著圖片等其他內容時不會合併，因此抓不到。
- 要不要保留原樣，看內容是誰寫的，不看資料的形狀。模型回覆的識別、簽章、加密內容與推理內容來自供應商，改掉會被拒絕，所以保留。工具結果與使用者訊息預設一律遮蔽，即使長得像供應商的格式也一樣。例外列在下方的保證範圍。
- LangChain 依訊息類別判斷是不是模型回覆，訊息自己標示的 `role` 不算。工具交回的模型回覆，只有每個欄位都和對話中同一則回覆相同的才保留原樣。用 LangChain 的 `model_dump()`、`dumpd()`、`message_to_dict()`、`content_blocks` 或 `convert_to_openai_messages()` 轉換過也可以，包括再轉回訊息物件。這只保證遮蔽不會改寫回覆，LangChain 自己轉換時搬動或省略的欄位不算。改過的回覆不算相同，包括用 `merge_message_runs()` 合併、`trim_messages()` 截短，或 `filter_messages()` 移除部分工具呼叫。其他一律遮蔽，訊息物件與字典還會在 `response_metadata` 標上 `portable_hooks_source`，讓之後的回合不把它當成模型寫的。`("assistant", 內容)` 這種寫法只遮蔽內容，沒有標記。類別、角色與類型不一致時，只要有一個寫成模型就會標記。這個欄位名稱保留給本套件，其他程式不要使用。所以工具內的 Agent 交接自己產生的推理內容時，簽章可能失效。直接從外部接收訊息物件的程式，要自己確認其中的 `AIMessage` 可以信任。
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
- 正文裡圖片與檔案區塊的網址、檔案代號與編碼後的內容。編碼內容的結構要符合 PNG、JPEG、GIF、WebP、PDF、ZIP（包括 Office 檔案）、WAV、Ogg 或 MP4，或解碼後是文字，才會保留。這只檢查基本結構，不保證檔案打得開，也不檢查裡面的內容，包括註解與附加資料。所以刻意拼湊、只有外殼的 JPEG、WebP、PDF、MP4 或 Ogg 可以夾帶個資而不被遮蔽。較早的版本會遮蔽其中五種拼湊的例子，這個版本可能保留。一般文字很少碰巧符合這些結構。其他內容照一般資料檢查，包括直接放入的文字、結構不符的檔案，以及 MP3、FLAC 與 WebM 等其他格式。真正的檔案很少碰巧符合內建規則，但自己加的規則太寬（例如 `\d+`）時會改壞這些格式。
- 使用者訊息與模型回覆。它們在狀態中是原文，送給模型時才遮蔽。`ToolStrategy` 的結構化輸出也是模型回覆，雖然 LangChain 會把它存成一則工具訊息。
- `Command` 更新的其他狀態欄位，以及直接放在 `Send` 清單裡的字典。
- 工具直接改寫的模型回覆。工具若在執行中修改對話裡既有的模型回覆，改寫後的識別、簽章與推理內容會當成模型寫的而保留。工具要新增內容時，請交回新的訊息。
- 正文區塊裡用來指出呼叫的欄位（`tool_use_id`、`tool_call_id`、`call_id`），而且值和對話中模型實際發出的呼叫相同。訊息自行填寫的其他識別照一般資料檢查。
- 正文區塊裡不是 JSON 資料的 Python 物件，例如 bytes、`Decimal` 與 `Enum`。整份正文是物件時，會先轉成文字再遮蔽。

工具需要回傳個資時，請放在正文，或只放查詢用的代號，讓程式另外取得資料。

使用時請注意：

- 遮蔽只認得固定格式，抓不到姓名與地址，也不處理 system prompt、圖片與檔案的內容，以及模型回覆中的推理內容。不能當成唯一的個資保護。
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
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_portable_hooks_runtime test_portable_skills_runtime
```

模型是腳本替身，資料都是合成的。技能按需讀取只在 Python 3.12 測過，3.11 尚未驗證。

## 新增平台

1. 依[上面的方式](#缺少權限時拒絕啟用)確認平台的權限清單。
2. 在 `adapters/` 新增一個模組，把平台格式轉成核心函式的參數，再把結果轉回去。規則留在核心。
3. 建立能力時用 `needs.require()` 檢查權限。
4. 用同一組任務，對照模型收到的內容與工具執行次數。
