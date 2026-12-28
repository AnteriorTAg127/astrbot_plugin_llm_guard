# astrbot_plugin_llm_guard

在群聊消息进入 LLM 前，先用关键词规则初筛，再用 LLM 结合会话上下文与群聊上下文进行合规判断，不合规则阻断调用并在 Web 面板记录，配置与关键词均可在 Web 修改。

## 功能

- **关键词初筛**：支持子串包含和正则匹配，命中即阻断 LLM 调用；纯 ASCII 关键词默认按整词匹配（词边界，可配置），避免子串误判
- **关键词命中后 LLM 复核**（可开关）：命中关键词后交 LLM 盲审复核（不告知命中词，消除锚定偏误，返回置信度），合规或低置信放行、不合规且置信度达阈值才阻断
- **LLM 兜底判定**（默认关闭）：未命中关键词的消息可选交 LLM 结合会话历史与群聊上下文二次审查
- **判定缓存**：LRU + TTL（默认 60 秒）缓存判定结果并合并同键并发判定（single-flight），重复/刷屏消息直接复用，降低 LLM 调用率。缓存键由「归一化文本 + 群 + 发送者 + 策略（含 `recent_chat_n`/`recent_group_m`）+ 判定模型」构成，**不含会话/群聊历史内容**；因此 TTL 内同群同人的同一文本（如「同意」）即使上下文变化也会复用旧结论，`/llm_guard reload` 与 `/llm_guard kw` 变更也不会清除已缓存的判定结论（仅 60 秒 TTL 到期或改动策略/模型才失效），上下文敏感场景可调小 `judge_cache_ttl` 或设为 0 禁用缓存。`judge_cache_ttl=0` 仅禁用缓存写入与命中，single-flight 仍合并同键并发突发；空发送者 ID 不写缓存，避免跨用户共享结论
- **群聊上下文收集**：自动维护群聊消息环形缓冲，供 LLM 判定参考
- **metrics 可观测**：LLM 调用率、缓存命中率（仅缓存命中）、并发合并次数（`single_flight_hits`）等进程级统计，`/llm_guard status` 与 Web 面板概览条均可查看；并发跟随者不计入 `cache_hits` / 缓存命中率
- **词库批量导入**：将 .txt 词库文件放入 wordlists/ 目录，在 Web 面板预览冲突（逐词标记 new/exists/conflict）、逐词选择跳过或覆盖、一键导入
- **管理员指令**：`/llm_guard` 指令组（status/on/off/judge/kw/reload）
- **Web 管理面板**：四 Tab（违规记录 / 关键词管理 / 配置 / 关键词导入），关键词管理支持搜索、排序、批量删除、JSON 导出；违规记录支持按群筛选与 `keyword_llm` 归因展示

## 安装

在 AstrBot 插件市场搜索 `astrbot_plugin_llm_guard` 安装，或手动克隆到 `data/plugins/`：

```
git clone https://github.com/AnteriorTAg127/astrbot_plugin_llm_guard.git
```

## 指令

| 指令 | 参数 | 说明 |
|------|-----|------|
| `/llm_guard` | 无 | 显示子指令帮助 |
| `/llm_guard status` | 无 | 查看当前开关/条数配置、判定缓存与统计（LLM 调用率/缓存命中率等） |
| `/llm_guard on` | 无 | 开启审查 |
| `/llm_guard off` | 无 | 关闭审查 |
| `/llm_guard judge on/off` | 无 | 切换关键词命中后 LLM 复核开关 |
| `/llm_guard kw list` | 无 | 列出当前关键词 |
| `/llm_guard kw add <word>` | word | 添加关键词（`/.../` 视为正则） |
| `/llm_guard kw del <word>` | word | 删除关键词 |
| `/llm_guard reload` | 无 | 重载关键词缓存 |

## 词库批量导入

1. 将 `.txt` 词库文件放入 `data/plugin_data/astrbot_plugin_llm_guard/wordlists/` 目录
2. 每行一个关键词，`#` 开头为注释行
3. 在 Web 管理面板「关键词导入」Tab 中勾选文件、预览冲突、一键导入

## 配置

参考插件 WebUI 配置面板。

## 开发

详见 `开发/` 目录下的设计文档。

## 版本

### v1.0.3
- 新增：判定缓存（LRU+TTL+策略哈希失效），重复/刷屏消息复用判定，降低 LLM 调用率
- 新增：置信度阈值 `llm_block_confidence`（默认 75）与盲审新 prompt（存疑放行、few-shot），存量默认 prompt 一次性自动迁移
- 新增：关键词词边界匹配 `keyword_word_boundary`（默认开，仅纯 ASCII 词），消除子串误判
- 新增：进程级 metrics 与 `GET /metrics` 端点，status 指令/Web 面板展示 LLM 调用率与缓存命中率
- 新增：`keyword_llm` 归因（关键词命中 + LLM 复核拒绝），前端同步徽章/筛选/详情
- 修改：双开关拆分——`llm_judge_enabled` 收窄为关键词复核；新增 `llm_fallback_enabled`（默认关）管未命中兜底，默认不再全量走 LLM
- 修改：盲审复核 prompt 不再告知命中关键词
- 修复：统计口径排除 `keyword_cleared` 放行记录；空文本/纯附件消息短路放行

### v1.0.2
- 新增：词库文件批量导入（wordlists/ 目录 + 关键词导入 Tab），支持预览冲突、逐词选择跳过/覆盖、一键导入
- 新增：关键词管理页面升级为表格列表，支持搜索筛选、4 种排序、批量删除、JSON 导出
- 新增：Web 管理面板从三 Tab 扩展为四 Tab

### v1.0.0
- 初始版本：审查钩子、关键词匹配、LLM 判定、Web 三 Tab 面板
