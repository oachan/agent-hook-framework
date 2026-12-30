# 把 Harness 功能封裝成能力

對應 [issue #2](https://github.com/oachan/agent-hook-framework/issues/2)。能力是一個普通函式：收設定，回傳 `agent.profile()` 需要的 `hooks` 與 `tools`。使用者只選能力與設定，不必知道內部掛了什麼。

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
- 兩份能力帶有同名 Tool 時，`agent.profile()` 會拒絕，不會覆蓋。需要多個技能來源時，請先合成一份 `Skills`。
- `agent.profile(skills=[...])` 是另一個功能：它把指引全文直接放進每次請求。

可執行範例（先照[技能實驗](skills-experiment.md#試跑)啟動服務與 Worker）：

```sh
uv run --no-sync python -m agent_hook_framework.examples.on_demand_skills.two_agents
```

兩個 Agent 都有名為 `order_summary` 的技能，但各自回答不同的識別碼。

## Skills 能力說明

| 項目 | 內容 |
| --- | --- |
| 設定 | `source`：技能目錄或 `Skills`。`only`：允許清單，省略時允許整個來源 |
| 提供的行為 | 每次請求加入一份技能名稱與描述；模型需要時才讀全文；拒絕清單外的技能 |
| 掛點與工具 | `before_model`（目錄）、`read_skill` Tool（讀取與授權） |
| 狀態範圍 | 無跨任務狀態。技能在建立 profile 時固定，隨每次任務存進 PostgreSQL |
| 限制 | 只讀 `SKILL.md` 本文，不含附檔 |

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
3. 用一個函式收設定，由同一份資料產生 Hook 與 Tool，避免兩邊不一致。只需要一半時，另一半不必回傳。
4. 權限由 Tool 自己檢查，不依賴 Hook 是否掛上。
5. 與手動掛載及原生行為各對照一次。

| 功能 | Hook | Tool | 還缺什麼 | 依據 |
| --- | --- | --- | --- | --- |
| Skills | 目錄 | 讀取與授權 | 附檔需要檔案存取 | 已實測 |
| 圖文轉換 | 足夠 | 不需要 | 最終模型的能力資訊 | 已實測 |
| 工具排除 | 隱藏並攔截 | 可自行拒絕 | 無 | 已實測 |
| 人工審批 | 只能拒絕 | 不足 | 暫停、保存待審參數與恢復 | 已實測拒絕，恢復需流程控制 |
| Memory | 注入快照 | 更新記憶 | 跨任務儲存 | 推論 |
| TodoList | 顯示清單 | 更新清單 | 跨輪狀態 | 推論 |
| Summarization | 裁切當次請求 | 不適用 | 額外模型呼叫與改寫保存的歷史 | 推論 |
| SubAgent | 不足 | 委派入口 | 子任務執行與隔離 | 推論 |

## 重跑

```sh
uv sync --locked --extra runtime --extra deepagents --extra temporal
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_capabilities
# 完整流程：先啟動服務並載入 dev.env
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_skills_runtime
```

[`combine()`](../src/agent_hook_framework/capabilities.py) · [Skills 能力](../src/agent_hook_framework/skills.py) · [封裝測試](../tests/test_capabilities.py) · [完整流程測試](../tests/test_skills_runtime.py)
