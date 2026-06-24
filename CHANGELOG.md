# Changelog

## [1.0.2] - 2026-06-24
### Added
- 词库文件批量导入：管理员将 .txt 词库文件放入 `wordlists/` 目录后，在 Web「关键词导入」Tab 中勾选并一键导入
- 预览功能：导入前预览关键词状态（新词/已存在/冲突），冲突项可逐条选择跳过或覆盖
- 3 个新 Web API 端点：`GET /wordlists/files`、`POST /wordlists/preview`、`POST /wordlists/import`

### Changed
- 关键词管理页面重做为表格列表：支持搜索筛选、4 种排序方式、逐行复选框批量删除、JSON 导出

## [1.0.0] - 2026-06-24
### Added
- 初始版本：群聊消息 LLM 内容审查插件
- 关键词初筛（子串包含 + 正则匹配）
- LLM 兜底合规判定（携带会话历史 + 群聊上下文）
- 管理员指令组 `/llm_guard`
- Web 面板：违规记录 / 关键词管理 / 配置（三 Tab）
- 违规记录持久化（SQLite）+ 状态管理
