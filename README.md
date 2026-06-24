# astrbot_plugin_llm_guard

在群聊消息进入 LLM 前，先用关键词规则初筛，再用 LLM 结合会话上下文与群聊上下文进行合规判断，不合规则阻断调用并在 Web 面板记录，配置与关键词均可在 Web 修改。

## 功能

- **关键词初筛**：支持子串包含和正则匹配，命中即阻断 LLM 调用
- **LLM 兜底判定**：携带会话历史和群聊上下文，交 LLM 二次审查
- **群聊上下文收集**：自动维护群聊消息环形缓冲，供 LLM 判定参考
- **词库批量导入**：将 .txt 词库文件放入 wordlists/ 目录，在 Web 面板预览冲突（逐词标记 new/exists/conflict）、逐词选择跳过或覆盖、一键导入
- **管理员指令**：`/llm_guard` 指令组（status/on/off/judge/kw/reload）
- **Web 管理面板**：四 Tab（违规记录 / 关键词管理 / 配置 / 关键词导入），关键词管理支持搜索、排序、批量删除、JSON 导出

## 安装

在 AstrBot 插件市场搜索 `astrbot_plugin_llm_guard` 安装，或手动克隆到 `data/plugins/`：

```
git clone https://github.com/AnteriorTAg127/astrbot_plugin_llm_guard.git
```

## 指令

| 指令 | 参数 | 说明 |
|------|-----|------|
| `/llm_guard` | 无 | 显示子指令帮助 |
| `/llm_guard status` | 无 | 查看当前开关/条数配置与近 24h 违规计数 |
| `/llm_guard on` | 无 | 开启审查 |
| `/llm_guard off` | 无 | 关闭审查 |
| `/llm_guard judge on/off` | 无 | 切换 LLM 兜底判定开关 |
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

### v1.0.2
- 新增：词库文件批量导入（wordlists/ 目录 + 关键词导入 Tab），支持预览冲突、逐词选择跳过/覆盖、一键导入
- 新增：关键词管理页面升级为表格列表，支持搜索筛选、4 种排序、批量删除、JSON 导出
- 新增：Web 管理面板从三 Tab 扩展为四 Tab

### v1.0.0
- 初始版本：审查钩子、关键词匹配、LLM 判定、Web 三 Tab 面板
