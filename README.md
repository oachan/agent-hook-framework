# Agent Hook Framework

用 `agent.profile()` 組合自己的 Hook、Tool 與 skill，建立可以直接執行的 Agent。SDK 負責 Temporal 上的 Agent 迴圈，並把對話原文存在 PostgreSQL，應用端不需要寫 Temporal 程式。

```python
from agent_hook_framework import agent

assistant = agent.profile(
    system_prompt="只根據查詢結果回答。",
    tools=[lookup_order],
    hooks=[MaskField("address")],
)
result = await assistant.run("訂單 A123 到貨了嗎？")
print(result.text)
```

目前是供本機測試的 MVP。能做什麼、不能做什麼，見[目前限制](docs/usage.md#目前限制)。

## 五分鐘試跑

需要 Docker 與 [uv](https://docs.astral.sh/uv/)，在專案根目錄執行。示範模型可離線使用，不需要 API key。

```sh
docker compose up -d
uv sync --locked --extra runtime
set -a; . ./dev.env; set +a
uv run --no-sync python -m agent_hook_framework.worker --app agent_hook_framework.examples.order_support.capabilities
```

如果 Worker 顯示 `RuntimeUnavailable` 後停止，通常是服務還沒準備好，等幾秒再執行最後一行。看到 `Agent Worker ready` 後，開另一個終端機：

```sh
set -a; . ./dev.env; set +a
uv run --no-sync python -m agent_hook_framework.examples.order_support.run --show-messages
uv run --no-sync python -m agent_hook_framework.examples.order_support.run --show-messages --no-hooks
```

第一次的地址被 Hook 改成 `***`，第二次沒有掛 Hook，顯示原始地址。Worker 的終端機會印出稽核紀錄。執行過程可在 <http://127.0.0.1:8233> 查看，裡面只有識別與控制資訊，沒有對話內容。

試完用 `docker compose down -v` 移除服務與資料。

接著可以修改 [`capabilities.py`](src/agent_hook_framework/examples/order_support/capabilities.py)，重新啟動 Worker 後再執行一次。寫法見[使用說明](docs/usage.md)。

## 文件

| 想做的事 | 文件 |
| --- | --- |
| 寫 Hook、Tool、skill，查參數、環境設定與錯誤 | [使用說明](docs/usage.md) |
| 把 Hook 與 Tool 封裝成可重用的能力 | [能力封裝](docs/capability-packaging.md) |
| 確認平台要提供哪些掛點、哪些能力可以移植 | [平台 Hook 最低需求與封裝指引](docs/platform-hooks.md) |
| 在 `agent.profile()` 與 LangChain 重用 Hook 規則、技能目錄與 `read_skill` | [跨框架重用 Hook 與技能](docs/portable-hooks.md) |
| 接上 MCP Server 的工具 | [MCP 能力與試跑](docs/mcp.md) |
| 把既有的 Pydantic AI 或 LangGraph 能力交給其他 Agent，評估遷移成本與行為差異 | [跨框架能力封裝與比較](docs/framework-portability.md) |
| 了解目標、Hook 契約與執行方式 | [架構](docs/architecture.md) |
| 沿用 Deep Agents middleware，或在本機執行 Deep Agents | [Deep Agents 整合](docs/middleware.md) |
| 修改本專案、執行測試 | [開發說明](docs/development.md) |

研究與歷史紀錄：[技能目錄與按需載入實驗](docs/skills-experiment.md) · [六項能力的移植盤點](docs/portability-inventory.md) · [wrap middleware 封裝實驗](docs/wrap-experiment.md) · [對話壓縮、Memory 與子 Agent 實驗](docs/capability-experiments.md) · [第一階段完成紀錄](docs/plan.md)
