# 天枢 · Tianshu

[English](README.md) · [总体架构与质量账](docs/system.zh-CN.md) · [试验与失效分析](docs/experiments.md) · [开源协议](LICENSE)

**六架无人机怎样在机械臂搬运工件时分担载荷？** 天枢把单个 2.5 m 氦气囊、柔性框架、六架四旋翼、牵引索、机械臂和安装座放进同一个 MuJoCo 仿真。当前版本 FloatWork U13 记录了从识别、抓取、搬运、安装到撤臂验收的全过程。

尖点控制组在正反向 3 N 扰动下，16 例全部保留了至少 10% 的单桨推力余量。转到 X 轴以外的 10 个方向，工件滑移均超过 1 mm，整机全部未通过。**目前只做了离线仿真，软件没有实机控制接口，尚未验证实际承载能力。**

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

## 全量重跑

两组共需约 5 GB 空间。程序只覆盖 `runs/` 下同名的本地生成文件，`results/` 中的公开基准保持不变。不要用 `python -O` 关闭审计断言。

~~~shell
python -m tianshu reproduce --version 12 --workers 4
python -m tianshu reproduce --version 13 --workers 4
~~~

## 参与研发

天枢借鉴了操作系统的设计过程。各分区共用质量、推力和时延预算，通过接口交换数据，最终按整机表现验收。参见[模块分工](docs/system.zh-CN.md)与[贡献指南](CONTRIBUTING.md)。

项目自有代码、文档、简化模型和仿真汇总采用 [Apache-2.0](LICENSE)。原始第三方机械图、PCB、固件和教学资料均未随仓库发布。请查阅[来源和授权说明](THIRD_PARTY_NOTICES.md)。
