# Changelog

## [1.0.3] - 2026-07-20
### Added
- 判定缓存（LRU + TTL 默认 60 秒 + policy_hash 失效 + 独立于 TTL 的 per-key single-flight）：重复/刷屏消息及同键并发判定复用同一结论，显著降低 LLM 调用率（`judge_cache_ttl` / `judge_cache_size` 配置，任一 ≤0 即禁用缓存，single-flight 仍合并并发突发）；缓存键不含会话/群聊历史内容但覆盖 `recent_chat_n`/`recent_group_m`，TTL 内同一文本在不同语境下复用旧判定，`/llm_guard reload` 不清除旧判定（敏感场景可调小 TTL 或禁用缓存），空发送者 ID 跳过缓存以避免跨用户共享结论
- 置信度阈值 `llm_block_confidence`（默认 75）：LLM 返回置信度低于阈值的拒绝判定视为存疑放行；新默认 system prompt 要求盲审返回 confidence、存疑放行并附 few-shot 示例
- 存量用户一次性默认配置迁移：仍为旧版默认 prompt 或旧默认 `judge_cache_ttl=300` 的配置自动升级为新盲审 prompt 与 60 秒 TTL；其余自定义值保持不变（显式设为 300 的 TTL 与旧默认值无法区分，也会迁移一次）
- 关键词词边界匹配 `keyword_word_boundary`（默认开启）：纯 ASCII 关键词按整词匹配，消除 `ass` 命中 `class` 等子串误判；中文等非 ASCII 词仍为子串匹配
- 进程级 metrics 计数器 + `GET /metrics` 端点：`/llm_guard status` 与 Web 面板展示 LLM 调用率、缓存命中率（仅缓存命中）与并发合并次数（`single_flight_hits`）
- 归因细分 `keyword_llm`：关键词命中 + LLM 复核拒绝的阻断单独记录，前端同步支持徽章展示、筛选与详情

### Changed
- 双开关拆分：`llm_judge_enabled` 语义收窄为「关键词命中后 LLM 复核」；新增 `llm_fallback_enabled`（默认关闭）控制未命中关键词消息的 LLM 兜底判定——默认不再对全量消息调用 LLM
- 盲审：复核 prompt 不再告知命中的关键词，消除锚定偏误
- `/llm_guard judge` 指令与帮助文案对齐新语义（关键词复核）
- 空文本/纯附件消息短路放行，不计入审查统计、不触发 LLM 调用

### Fixed
- 统计口径修正：`count_recent` / `group_stats` 排除 `keyword_cleared`（关键词命中但 LLM 复核放行）记录，违规计数不再虚高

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
