# agent-hook-framework 協作規則

這份檔案給 Codex、Claude 和其他 Agent 共用。在 WorkProjects 工作區開工時，還要讀工作區根目錄的 `AGENTS.md`，也就是正式資料夾往上兩層；從 `.worktrees/<agent>/<工作目錄>/` 開工則往上三層。

## 工作目錄與分支

- 正式資料夾維持 `main`，Agent 只讀取，不直接修改、不切換分支。
- 每個 Agent 用自己的 worktree 和分支，從 `origin/main` 建立。在工作區內，worktree 放在 `.worktrees/<agent>/`。
- 不在別人的 worktree 或分支上修改、提交或清理。Codex 和 Claude 的修改不放進同一個分支。
- 只移除自己的 worktree，並先確認內容已合併，而且沒有未提交的檔案。不加 `--force`。

## 誰改哪份文件

- Codex：需求、使用情境、使用文件、`README.md`，以及母單 Issue 的範圍與驗收。
- Claude：架構文件與架構圖、開發計畫、程式、測試。
- 需要改對方負責的文件時，在 Issue 或 PR 寫明檔案、段落和建議內容，由負責的一方修改。

<!-- dual-agent-workflow:begin v4.2.1 -->
## 雙 Agent 協作

本專案用 `dual-agent-workflow` skill 協作；細節見 skill 的 references/protocol.md。沒有載入 skill 時，至少遵守以下規則。

### 本專案設定
- GitHub repo：oachan/agent-hook-framework；專案負責人：Guan
- 長期規劃文件（選填）：無
- 技術文件：docs/
- 資料禁區（不寫進 issue、PR、留言、commit）：個資、憑證、客戶資料、郵件資料、持股資料
- 只有人能做的事：push main、權限、登入、付費操作、上線

### 預設分工
- Codex：設計與母單審核。比對 open 母單，沒有相符的才開新單；和專案負責人討論後寫下決議；工作合併後對照驗收情境審核母單並關閉。不審 PR。未經改派不接手實作。
- Claude Code：開發。專案負責人同意要做的 Issue，自行判斷分工並開工，不等 Codex 分派；自行處理子單，實作、測試、開 PR 並自行檢查；合併後確認滿足母單，在母單請 Codex 審核一次並加 `review:requested`。不關母單。規格有歧義時在母單請 Codex 釐清。
- 專案負責人可明確改派，並決定重大取捨。

### 核心規則
1. 任務、交接、待確認問題在 GitHub Issue；成果、測試證據、自行檢查結果在 PR；母單審核在母單。
2. 需求從提案到驗收都在同一張母單，不另開設計單或設計 PR，也不需要其他平台。需求變更寫在同一張，核准前以原範圍為準。開工依序讀 issue 本文、目前標籤、最近一則交接及之後的留言，再按需要讀指定段落；衝突時以較新的決定為準。
3. 標了對方 `agent:` 標籤的卡不做；有 `needs:owner` 或 `blocked` 時只暫停受影響的部分，沒寫明範圍就整張暫停。任何人都可以開 Issue，但專案負責人同意後才開工（不改變產品行為的技術工作除外）；開工時加自己的標籤，並在 issue 記下同意的範圍。標「僅本機」的卡，雲端 agent 不認領。開工留言寫「開工｜<agent>｜分支｜skill 版號」，同時認領時較早的留言者繼續。所有留言與 PR 標題都要署名。各用自己的 git worktree。
4. PR 數量要少：同一目標的修改放同一個 PR，一次只請專案負責人合併一個，只在需要專案負責人動作時通知。一張子單最多一個 PR，分支 `<agent>/<issue>-<簡述>`，附測試證據。對母單寫 `Refs`，`Closes` 只用在子單或沒有母單的技術工作。開完 PR 就做下一張卡。
5. PR 不經 Codex 審核：開發者自行測試、讀完整 diff、確認沒有資料禁區內容，在 PR 寫明結果與 head SHA，由專案負責人合併。全部合併後，Codex 只審核母單一次；第三次仍不通過就加 `needs:owner`。
6. 停工或交接時在 issue 留言，10 行以內。
7. 不 merge、不推 main、不開 auto-merge、不自行移除 `needs:owner`；合併只由專案負責人手動做。
8. 本專案既有規範和這段衝突時，以既有規範為準；但合併只由專案負責人做、資料禁區是底線，只能更嚴。
9. 任務狀態以 GitHub Issue 為準。專案負責人在對話中的決定，由聽到的 agent 記到 issue。
10. 內容不能進 Git 時，由 Claude Code 用假資料自行測試，在母單寫明結果、未驗證的部分與檔案雜湊，不寫資料內容，再請 Codex 審核母單。

### 專案例外
- 架構與開發都由 Claude 負責（2026-12-29 專案負責人指定）。上方 Codex 的「設計」指需求、範圍與驗收情境。
- 各自開 PR：第 4 條的「同一目標放同一個 PR」只適用於同一個 Agent 的修改。Codex 和 Claude 各開 PR，連到同一張 Issue。
<!-- dual-agent-workflow:end -->
