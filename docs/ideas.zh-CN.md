# 天枢灵感雷达

在仓库根目录运行 `python -X utf8 -m tianshu.ideas --open`，或在 Windows 上双击「启动灵感雷达.cmd」。打开[本机看板](http://127.0.0.1:8766/)后，切到「按跟进阶段」即可拖动卡片。数据保存在 `output/ideas/radar.sqlite3`。

「录入灵感」把检索词发送给 GitHub，省略时使用标题。「更新项目」刷新公开仓库的最新提交和版本。两项操作都不调用付费模型。

## OpenRouter

雷达从项目根目录的 `.env.ideas` 读取专用配置。文件由 Git 忽略。下面的例子引用单独的 UTF-8 文本文件。

```ini
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY_FILE=C:/path/to/keys.txt
OPENAI_API_KEY_LABEL=radar
TIANSHU_IDEA_MODEL=openai/gpt-5.4-mini
```

密钥文件中单独一行采用 `radar: <OpenRouter 密钥>` 格式，冒号前的标签需与配置完全相同。程序只把匹配项作为本次请求的 `OPENAI_API_KEY`。更换密钥时保留标签，下一次执行时自动读取。移动文件后需修改 `OPENAI_API_KEY_FILE`。也可以省略文件和标签两行，通过进程环境变量 `OPENAI_API_KEY` 传入 OpenRouter 密钥。

雷达通过 [OpenRouter Responses API](https://openrouter.ai/docs/api/reference/responses/web-search) 调用 `https://openrouter.ai/api/v1/responses`，使用 [OpenRouter 联网搜索](https://openrouter.ai/docs/guides/features/server-tools/web-search)。模型接收日期、研究方向、公开灵感标题和近期公开项目进展。手动录入的标题只在本机参与去重，描述也留在本机。模型和搜索按 OpenRouter 账户实际用量计费。

## 每日搜集

在 PowerShell 中运行一次搜集并保留当天的报告。

```powershell
$day = Get-Date -Format yyyy-MM-dd
python -X utf8 -m tianshu.ideas --daily --save-report "output/ideas/$day.json"
```

程序先同步 GitHub，再检索近 14 个自然日内的资料。仅接收有来源、日期符合要求的新建议，每次最多 3 条。看板「采集记录」会显示匹配数量及异常。模型授权或联网失败时，已更新的项目仍然保留。

定时执行由本机 Codex 计划任务负责，网页可以关闭。已有当日报告时，使用 `python -X utf8 -m tianshu.ideas --import-report "output/ideas/$day.json"` 重试导入，不重复调用模型。只同步 GitHub 可使用 `python -X utf8 -m tianshu.ideas --sync`。
