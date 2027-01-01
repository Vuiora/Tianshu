# 天枢 · Tianshu

[English](README.md) · [总体架构与质量账](docs/system.zh-CN.md) · [试验与失效分析](docs/experiments.md) · [开源协议](LICENSE)

**天枢灵感雷达**　运行 `python -m tianshu.ideas --open` 查看[本机看板](http://127.0.0.1:8766/)，录入灵感、匹配公开项目、跟踪提交和版本发布。[每日搜集与 OpenRouter 配置](docs/ideas.zh-CN.md)

**当前 MVP · 定点呼叫无人机**　运行 `python -m tianshu.station`，打开[呼叫点](http://127.0.0.1:8765/)和[值班台](http://127.0.0.1:8765/desk)。一个按钮对应一个固定目的地。仅模拟请求、接单、到点和返程。[试用与点位配置](docs/station.zh-CN.md)

**应用示例 · 实验室巡检**　离场检查和异常交接。[试点方案](docs/lab-inspection.zh-CN.md) · [离线检查表](docs/lab-inspection.html)（下载后用浏览器打开）

**CNC 首件接手**　[复制完整委托 Prompt](docs/cnc-handoff-prompt.zh-CN.md) · [下载 L2 R1 车间包](https://raw.githubusercontent.com/Vuiora/Tianshu/main/manufacturing/L2-R1/Tianshu-U13-L2-R1.zip) · [校验与检验记录](manufacturing/L2-R1/README.md)

在仓库根目录运行 `python -B tools/check_cnc.py --prepare`，可核对 15 对图模并在本机生成 206 项首检工作表。仅限断电、离机、无载试样。U14c 的仿真结果不会改动加工图或签发实物许可。

飞行就绪门禁见[分阶段放飞要求](docs/flight-readiness.zh-CN.md)。`python -m tianshu preflight` 只读检查仿真和证据，不连接飞控，也不会解锁电机。WS63 Wi-Fi 台架接入步骤见[WS63 安装与联调](docs/ws63-install.zh-CN.md)，`python -m tianshu link-check` 只读取脱敏测量记录。

实机资料按[证据采集表](docs/physical-evidence.zh-CN.md)填写。模板在 `inputs/physical_evidence.template.csv`，填写版保存在 `output/实物采集/实测记录.csv`，随附的实测文件留在本机。

U14 离线候选见[维修与配重对照](docs/u14-transfer.zh-CN.md)和[起降绳槽复核](docs/flight-clearance.zh-CN.md)。U14c 仍存在叠加偏差与单机失推失败，U13 基准保持原样。

**六架无人机怎样在机械臂搬运工件时分担载荷？** 天枢把单个 2.5 m 氦气囊、柔性框架、六架四旋翼、牵引索、机械臂和安装座放进同一个 MuJoCo 仿真。归档基准 FloatWork U13 记录了从识别、抓取、搬运、安装到撤臂验收的全过程。WS63 Wi-Fi 已作为独立的通信台架输入接入，仍不替代飞控协议。

**U14c 仅限离线研究，实机未放行。** 维修基准通过 60/60，每架增重 30 g 且主囊净提力减少 2 N 时通过 0/12。机械臂停放的独立起降试验采用 130 mm 模拟托架槽，通过 41/49，单机永久失推通过 0/6。起降与作业没有连续执行，尚未验证实际承载能力。

下图为 U13 归档基准。尖点控制组在正反向 3 N 扰动下，16 例全部保留了至少 10% 的单桨推力余量。转到 X 轴以外的 10 个方向，工件滑移均超过 1 mm，整机全部未通过。

![反向加载时的单桨余量、六机接力和模式切换](docs/U13.png)

## 复现一个结果

在仓库根目录用 Python 3.10 或更新版本运行。第一条检查命令只使用标准库。

~~~shell
git clone https://github.com/Vuiora/Tianshu.git
cd Tianshu
python -m tianshu verify
~~~

创建并激活虚拟环境后，安装仿真依赖。以下两个工况分别用于复现通过和失败。

~~~shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tianshu run --case cuspautoN0
python -m tianshu run --case y300autoP0
~~~

`overall` 表示本轮仿真是否通过，`reference` 是归档结论。两者一致时命令返回 0，因此失败样例也能用于回归测试。用 `python -m tianshu list` 可查看全部工况。

## 对照结果

U13 采用单机低压推力上限 23.444 N、接力指令延迟 30 ms、带件总质量 28.763821 kg。表格后三列只统计反向 8 例。

| 接力控制 | 正向 | 反向 | 最小指令余量 | 最小响应余量 | 平均切换次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原分工 | 8/8 | 0/8 | 9.692% | 10.331% | 无切换机制 |
| 双阈值滞回 | 8/8 | 8/8 | 10.024% | 10.412% | 141 |
| 滤波滞回 | 8/8 | 8/8 | 10.042% | 10.413% | 18.5 |
| 尖点模型 | 8/8 | 8/8 | 10.067% | 10.413% | 8 |

尖点模型相对滤波滞回减少了 56.8% 的反向切换，最小指令余量只增加约 0.025 个百分点。撤销 1 号机接力资格，或把接力延迟加到 50 ms，反向试验都未通过。试验组包含刻意施加的失效条件，合计通过比例不代表真机可靠率。

| 试验集 | 研究内容 | 结果入口 |
| --- | --- | --- |
| U12 · 80 例 | 按需分工、关闭分工、固定角色、逐机请求、边界和方向 | [逐例验收](results/u12/scorecard.csv) · [分组](results/u12/groups12.csv) · [叠加对照](results/u12/interactions.csv) |
| U13 · 84 例 | 四种接力控制、时延与接力资格、方向 | [逐例验收](results/u13/scorecard13.csv) · [分组](results/u13/groups13.csv) · [连接座](results/u13/eyes13.json) |
| U14 系列 | 324 次维修、147 次独立起降、52 组静力下界 | [配重对照](results/u14/u14_trim_study.csv) · [宽槽起降](results/u14/cycleswltall.csv) · [各锚点受力](results/u14/u14_load_bounds.csv) |

## 重跑 U12 和 U13

两组共需约 5 GB 空间。程序只覆盖 `runs/` 下同名的本地生成文件，`results/` 中的公开基准保持不变。不要用 `python -O` 关闭审计断言。

~~~shell
python -m tianshu reproduce --version 12 --workers 4
python -m tianshu reproduce --version 13 --workers 4
~~~

## 参与研发

天枢借鉴了操作系统的设计过程。各分区共用质量、推力和时延预算，通过接口交换数据，最终按整机表现验收。参见[模块分工](docs/system.zh-CN.md)与[贡献指南](CONTRIBUTING.md)。

项目自有代码、文档、简化模型和仿真汇总采用 [Apache-2.0](LICENSE)。原始第三方机械图、PCB、固件和教学资料均未随仓库发布。请查阅[来源和授权说明](THIRD_PARTY_NOTICES.md)。
