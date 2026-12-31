# 把 Pydantic AI 與 LangGraph 的成果交給其他 Agent

對應 [issue #6](https://github.com/oachan/agent-hook-framework/issues/6)。以同一個任務「依權限讀取指引」比較原生寫法與封裝後的行為，範例在 [`examples/portable_guides`](../examples/portable_guides)。

結論：

- **只需要規則與資料時，抽出核心函式**。它在兩個框架都適用，不必安裝來源框架。合法輸入與業務上的拒絕，結果與原生相同；參數檢查的差異見下方對照。
- **Pydantic AI 的 Toolset 可以原封不動放進 Tool**，但重試次數上限不會保留，連線也改成每次呼叫開關一次。
- **LangGraph 的圖可以放進 Tool，暫停則無法保留**。圖暫停時會正常返回，Tool 必須自己辨認，否則會被當成成功。

模型都是固定腳本，資料是合成的，只驗證資料流，不代表真實模型的反應。沒有在正式平台上驗證。

## 四種封裝

| 做法 | 模組 | 需要平台提供 | 適合 |
| --- | --- | --- | --- |
| 抽出核心函式 | [`from_core`](../examples/portable_guides/src/portable_guides/from_core.py) | 只靠 Tool | 規則與框架無關 |
| 保留 Toolset | [`from_pydantic.guides`](../examples/portable_guides/src/portable_guides/from_pydantic.py) | 只靠 Tool | 工具多，或依賴 Pydantic AI 的驗證 |
| 保留整個 Pydantic AI Agent | `from_pydantic.guide_specialist` | 只靠 Tool | 需要原本的重試上限，或內層要自己判斷 |
| 保留圖 | [`from_graph`](../examples/portable_guides/src/portable_guides/from_graph.py) | 只靠 Tool，暫停後要接續同一次任務則需要控制執行流程 | 有條件路由或狀態合併 |

依權限變動的 instructions 另外需要 Hook 改寫提示詞，前兩種做法都附有這個 Hook。平台不允許改寫時拿掉 Hook，Tool 照樣檢查權限並說明拒絕原因，只是模型事先不知道能讀哪些指引。

## 使用

```python
from agent_hook_framework import agent
from portable_guides.from_core import guides        # 或 from_pydantic、from_graph

team_a = agent.profile(name="team_a", **guides("team_a"))
team_b = agent.profile(name="team_b", **guides("team_b"))
```

`policy_ref` 指向作者或部署者設定的權限，不會出現在模型看到的參數裡。Worker 以 `--app portable_guides.from_core` 載入對應模組。

保留整個 Pydantic AI Agent 時，改用 `guide_specialist(policy_ref, model_ref)`。Worker 應用必須先將內層模型登錄到 `portable_guides.from_pydantic.AGENT_MODELS[model_ref]`，並透過 `--app` 載入這份設定。外層 Profile 的模型與內層 Agent 的模型分別設定。接收者還要決定如何辨認內層的業務拒絕，因為內層模型正常回答時，外層 Tool 只會取得回答文字。

需要在任務之外恢復 LangGraph 時，安裝 `portable-guides[langgraph-resume]`，由 Worker 與核准程序設定可存取同一份持久資料的 `portable_guides.from_graph.checkpointer`，並使用 `guides(policy_ref, resumable=True)`。應用負責驗證核准者身分、管理單號與權限的對應、清理 checkpoint，以及在結束時關閉儲存資源。預設的 `portable-guides[langgraph]` 不包含 SQLite 恢復依賴。

## 作者打包清單

| 項目 | Pydantic AI | LangGraph |
| --- | --- | --- |
| 原本的程式 | [`native_pydantic.py`](../examples/portable_guides/src/portable_guides/native_pydantic.py)，不必修改 | [`native_graph.py`](../examples/portable_guides/src/portable_guides/native_graph.py)，不必修改，交付尚未編譯的圖 |
| 公開入口 | `guides(policy_ref)`、`guide_specialist(policy_ref, model_ref)` | `guides(policy_ref, resumable=False)`、`resume(ticket, policy_ref, approved)` |
| 固定版本 | `pydantic-ai-slim==2.85.0` | `langgraph==1.3.4`，要接續時加 `langgraph-checkpoint-sqlite==3.2.0` 或其他持久 checkpointer |
| 相依注入 | Tool 依 `policy_ref` 建立 `deps`。金鑰與連線由 Worker 端取得，不放進設定 | Tool 把 `policy_ref` 與參數轉成圖的輸入 |
| 狀態由誰持有 | 無跨呼叫狀態 | 預設無。`resumable=True` 時由應用的 checkpointer 持有 |
| 清理 | Toolset 每次呼叫後自動關閉，出錯時也會關閉 | 預設不需要。checkpoint 不會自動刪除，應用要自行清理 |

Pydantic AI 在一般執行時會嘗試連線檢查新版本。不希望對外連線時，在 Worker 設定 `PYDANTIC_AI_NO_VERSION_CHECK=1`。

## Pydantic AI：原生與封裝

除了另外註明的項目，結論都來自[測試](../tests/test_guides_pydantic_runtime.py)。

| 行為 | 抽出核心 | 保留 Toolset | 保留整個 Agent |
| --- | --- | --- | --- |
| 正常、無權限、需要核准、不存在的指引 | 完整 | 完整 | 部分，外層只看到最後答案。除了不存在的指引，都已實測 |
| 無權限時讀取正文 | 零次 | 零次 | 零次 |
| 參數錯誤後改正 | 部分，錯誤文字不同 | 部分，錯誤文字不同 | 推論完整 |
| `ModelRetry` 後改正 | 完整 | 完整 | 完整 |
| 重試用盡 | 無法保留 | 無法保留 | 完整，外層收到錯誤 |
| 模型看到的參數說明與上下限 | 部分 | 部分 | 不適用，外層只有 `question` |
| 動態 instructions | 完整，需要 Hook | 完整，需要 Hook | 完整，不需要 Hook |
| 不同權限並行 | 完整 | 完整 | 未驗證 |
| 連線開關 | 不適用 | 部分，每次呼叫一次 | 內層每次執行一次 |

- **參數說明**：要在 Tool 上重寫一次型別標註。唯一的差異是 schema 少了 `additionalProperties: false`，但多餘的參數仍會被拒絕。
- **重試用盡**：上限設為 1 時，原生在第二次失敗後結束，工具進入 2 次。封裝後會持續到 `max_turns`，設為 4 時工具進入 3 次，任務以 `TurnLimitExceeded` 結束。
- **整個 Agent 的拒絕看起來像成功**：內層因無權限或需要核准而沒有讀取時，內層模型仍會正常回答，外層 Tool 因此顯示成功，內容是內層的回答。只有重試用盡這類讓內層中斷的錯誤，外層才會收到錯誤。需要可靠辨認拒絕時，不要用這個做法，或讓內層改回傳結構化結果。
- **非預期的錯誤**：原生直接拋出，工具進入 1 次。範例的 Tool 標為 `idempotent=True`，所以 Temporal 會嘗試 3 次，每次都有開啟和關閉連線。
- **`RunContext`**：Toolset 在 Pydantic AI 之外執行，拿不到真正的模型、對話紀錄與重試次數。讀取這些欄位的工具不適合這個做法。

## LangGraph：原生與封裝

結論來自[測試](../tests/test_guides_graph_runtime.py)。

| 行為 | 抽出核心 | 保留圖 |
| --- | --- | --- |
| 合法參數：正常、無權限、不存在的指引、超過節數 | 完整 | 完整 |
| 參數型別與範圍的檢查 | 部分，比原生嚴格 | 部分，比原生嚴格 |
| 條件路由與狀態合併 | 不適用，沒有圖 | 完整，但狀態只存在於單次呼叫 |
| 不同權限並行 | 完整 | 完整 |
| 暫停等人確認 | 無法保留，回報錯誤 | 無法保留，回報錯誤 |
| 核准後取得結果 | 無法保留 | 部分，由應用在任務之外完成 |

### 參數檢查的差異

原生的圖以 `TypedDict` 描述狀態，執行時不檢查型別。Tool 會在執行前檢查。以 `refund` 的 `section` 為例：

| `section` | 原生圖 | 兩種封裝 |
| --- | --- | --- |
| `0` | 讀到最後一節，因為 Python 接受負的索引 | 拒絕，沒有讀取 |
| `"2"` | `TypeError`，沒有讀取 | 轉成 2，讀到第二節 |
| `"two"` | `TypeError`，沒有讀取 | 拒絕，沒有讀取 |

### 暫停不能當成成功

`agent.profile()` 不能暫停。原生的圖在暫停時不會拋出錯誤：

| 情況 | 圖的回傳 | 暫停前的寫入 |
| --- | --- | --- |
| 節點呼叫 `interrupt()` | 帶有 `__interrupt__`，沒有答案 | 已經發生 |
| 以 `interrupt_before` 停在節點之前 | 沒有任何標記，也沒有答案 | 沒有發生 |

所以接合層只在取得答案時回報成功，其他情況都拋出 `agent.ToolError`。範例預設在會暫停的節點之前停下，不送出申請。如果不知道哪個節點會暫停，暫停之後的步驟仍是零次，但**暫停之前已送出的申請收不回來**。

### 在任務之外接續

應用提供持久 checkpointer，並使用 `guides(policy_ref, resumable=True)` 時，模型會收到帶有單號的錯誤。應用確認核准者身分後呼叫 `resume()`，取得內容。

- 原本的任務不會繼續，要由應用把結果放進新的任務。
- **恢復時，暫停的節點會從頭執行**。範例中的申請因此送出 2 次，這是原生的行為。暫停之前的寫入要能安全重複，或放在另一個節點。
- 恢復時不會重跑檢查節點，所以 `resume()` 會重新檢查權限。其他權限的單號、已撤回或已刪除的權限，以及已完成的單號都會被拒絕。`policy_ref` 只識別權限設定，不能代替個別使用者的身分驗證。
- **核准值只接受 `True` 或 `False`**。原生節點只看值的真假，文字 `"false"` 會被當成核准，所以 `resume()` 遇到其他型別一律報錯，單號保留等待。
- 同一任務的兩次申請各有單號，互不影響。重用 `thread_id` 會讀到前一次的狀態：範例中，被拒絕的呼叫仍帶著前一次的正文。
- SQLite checkpointer 換一個程序後仍可接續。記憶體 checkpointer 不行。
- **同時核准**：原生的圖同時收到兩次核准時，核准與讀取各執行兩次。`resume()` 在同一個程序內擋下第二次，包括來自其他執行緒的核准。核准入口有多個程序時，應用必須自行保證同一單號只處理一次，並讓有副作用的操作可以去重。跨程序的情況沒有測試。

## 遷移成本

| 做法 | 改原本的程式 | 接合程式（非空白行） | 比核心多出的套件 | 額外模型呼叫 | 維護風險 |
| --- | --- | --- | --- | --- | --- |
| 抽出核心 | 新增 17 行核心函式 | 22 | 0 | 0 | 原生與核心各有一份規則，改一邊要改兩邊，除非讓原生改用核心 |
| 保留 Toolset | 0 | 32 | 6 個 | 0 | 自行建立 `RunContext`，升級後要重跑對照 |
| 保留整個 Agent | 0 | 14，另加共用 3 | 同上 | 由 2 次變成 4 次 | 內外兩層各自重試與計費，外層 Hook 看不到內層步驟 |
| 保留圖 | 0 | 34，`resume()` 另加 22 | 5 個。要用 SQLite 接續時再加 3 個 | 0，這張圖沒有模型 | 圖新增會暫停的節點時，要更新 `PAUSING_NODES` |

- 接合程式不含抽出核心與保留 Toolset 共用的 6 行提示詞函式。
- 使用端都一樣：安裝套件、Worker 加 `--app`、提供模型。要接續暫停的圖時，還要提供 checkpointer 與核准入口。
- 本輪以 Python 3.12 的乾淨環境驗收。安裝 `agent-hook-framework[runtime]` 與不含來源框架的 `portable-guides` 共 40 個套件（包含這兩個），以上增量均以這個環境為基準。Python 3.11 曾在較早版本執行，未以本次待審版本重新驗證。
- Pydantic AI 多出 `genai-prices`、`griffelib`、`logfire-api`、`opentelemetry-api`、`pydantic-ai-slim`、`pydantic-graph`。
- LangGraph 多出 `langgraph`、`langgraph-checkpoint`、`langgraph-prebuilt`、`langgraph-sdk`、`ormsgpack`。SQLite 接續再加 `aiosqlite`、`langgraph-checkpoint-sqlite`、`sqlite-vec`。
- 真實 token、延遲與維護工時沒有量測。

## 怎麼選

1. **規則只依賴輸入資料** → 抽出核心，包成 Tool。原本的核准步驟也要一起搬，否則會變成不必核准就能讀取。
2. **還要告訴模型目前的權限或狀態** → 再加 Hook，並確認平台允許改寫提示詞。
3. **只改寫模型看到的內容，不執行動作** → 只用 Hook，見[能力封裝](capability-packaging.md#選擇打包做法)。
4. **工具多，或驗證邏輯不想重寫** → 保留 Toolset。
5. **需要條件路由或合併多個步驟的狀態** → 把圖放進 Tool，並辨認暫停。
6. **必須保留重試上限，或內層要自己判斷** → 把整個 Agent 放進 Tool，並接受額外的模型呼叫。
7. **任務必須暫停後接著執行** → 保留原 runtime，不建議移植。

四種做法共同需要的介面只有三項，不需要通用轉換器：

- 一個收 `policy_ref`、回傳 Hook 與 Tool 的函式，設定都是純資料。
- Tool 自己檢查權限，不依賴 Hook。
- 可預期的失敗轉成 `agent.ToolError`，沒有取得結果就不算成功。保留整個 Agent 時做不到這一項，因為內層的拒絕只會以文字回答呈現。

## 重跑

先啟動服務並載入 `dev.env`，見[開發說明](development.md#執行測試)。

```sh
uv sync --locked --extra runtime --extra deepagents --extra temporal --extra mcp
uv pip install pydantic-ai-slim==2.85.0 langgraph==1.3.4 langgraph-checkpoint-sqlite==3.2.0
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_guides_pydantic_runtime test_guides_graph_runtime
```

沒有安裝來源框架時，完整測試會跳過這些模組。`uv sync` 會移除這些額外套件，之後要重新安裝。輸出中的 traceback 是刻意製造的失敗，以最後的 `OK` 為準。

在乾淨環境安裝並執行接收者範例。以下是 Pydantic AI，核心用 `portable-guides` 與 `core`，LangGraph 用 `portable-guides[langgraph]` 與 `graph`：

```sh
uv build --wheel -o /tmp/guides-demo/dist .
uv build --wheel -o /tmp/guides-demo/dist examples/portable_guides
cp examples/portable_guides/receiver.py /tmp/guides-demo/
cd /tmp/guides-demo
uv venv --python 3.12
uv pip install 'portable-guides[pydantic-ai]' 'agent-hook-framework[runtime]' --find-links dist
.venv/bin/python -m agent_hook_framework.worker --app portable_guides.from_pydantic --app receiver
```

另一個終端機載入 `dev.env` 後，在 `/tmp/guides-demo` 執行 `.venv/bin/python receiver.py pydantic`。三種做法都會印出相同的五行：兩個 Agent 各讀到自己的指引，並被拒絕讀取對方的，需要核准的指引則回報沒有讀取。

## 參考

[Pydantic AI Toolsets](https://pydantic.dev/docs/ai/tools-toolsets/toolsets/) · [自訂 Capability](https://pydantic.dev/docs/ai/capabilities/custom/) · [LangGraph Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) · [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
