# Agent Hook Framework 實作意圖

## 要解決的問題

平台已將 Agent Loop 的模型與工具呼叫拆成 Temporal Activities。新增應用層的提示調整、驗證或追蹤時，團隊需要一個穩定的擴充點，才能各自在 Worker 啟動時組合行為，沿用共用的 Workflow 與 Activity 對外契約。

## 預期成果

- 應用開發者可以在既有 Model／Tool Activity 的前後掛入型別化 Hook。平台繼續管理 Workflow、Activity 調度、Retry 與 Timeout。
- Hook Core 可脫離 Temporal、Deep Agents 與 LangGraph 獨立測試。整合層負責把平台資料映射成 Hook Context。
- 選用 `UnsupportedContentMiddleware` 驗證既有 middleware 的可攜性。用同一份歷史證明模型能力可以決定當次 request 的內容，同時保留後續呼叫可用的原始訊息。
- MVP 驗收包含現有呼叫相容性，以及工具完成後發生 Hook 失敗時的重試與去重行為。

## 本輪取捨

採 Hook-first，第一版限於 Model／Tool 前後四個點。Dispatcher 依註冊順序執行，Transform Hook 回傳更新後的同型別 Context。Middleware 移植採逐一驗證與具名支援。Agent 起訖、通用 handler／continuation、流程跳轉、Hook 自訂重試，以及依賴持久狀態或額外執行能力的 middleware，均留待後續評估。

設計草案以 Temporal Hook MVP 為第一個正式交付，之後驗證 Hook 範例，再交付 Deep Agents adapter。相容性調查的 P0 指的是第一個 adapter PoC，適合提前用本機 stub 驗證資料契約。

## 來源與後續文件

- [Temporal MVP 架構設計與跨框架擴充](https://app.notion.com/p/4393fec3cd3781e388ecdd48004dda2a)
- [Deep Agents Middleware Survey｜Hook 轉換相容性分析](https://app.notion.com/p/4393fec3cd3781cda9bee9a68d2f3556)
- [規格與驗收](spec.md) · [實作計畫](plan.md)
