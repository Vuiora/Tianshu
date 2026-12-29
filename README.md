# EmberRelay · 烽迹

**面向建筑防火的三机协同巡检与证据回传仿真**

当走廊封闭、链路连续丢包时，三架无人机能否在时限内返回，并把巡检记录完整交给基站？本项目联合评估绕行、任务转交、分区调整与四时隙回传。

| 仿真指标 | 基线 | 改良方案 |
| --- | ---: | ---: |
| 20 张建筑图，同等工时预算下的候选点覆盖率 | 46.50% | 52.48% |
| 单通道封闭，长期丢包率 5%、平均连丢 5 包时，按时返回且记录交齐的比例 | 8.67% | 66.89% |

第二项包含 7,882 个封路案例，每例回放 256 次，未排入任务也计为失败。以上为项目内部基线对比，未与 RACER 或 M-TARE 同场测评。

本仓库从 [天枢](https://github.com/Vuiora/Tianshu) 巡检复算包独立整理，更新了本说明和校验清单，保留原始算法、数据摘要及许可。

本包在二维建筑图上模拟封路后的三机调度，在独立的固定烟感数据上模拟证据队列。离线调度器只读图和一条封闭边。所有方案均不接入飞控、相机、报警或无线设备。本文中的机时为抽象工作量。不要用作实飞控制指令。

## 先看一个例子

在克隆后的 EmberRelay 仓库根目录中运行。Python 3.14.7、NumPy 2.5.3 和 OpenCV 5.0.0.93 为本次 Windows 复算环境。检查包只需要 Python 标准库。若需安装依赖，建议使用新建的虚拟环境。

    python -B reproduce.py --check-only
    python -m pip install -r requirements.txt
    python -B simulation/dispatch.py --layout office_i --cut 332 333
    python -B simulation/dispatch.py --layout office_i --cut 332 333 --strict

第一条调度使用包内预计算的原始路径事实图，返回任务分配、时限、分块码与四槽安排。在命令末尾加 --output example.json 可另存包含三条完整路线的新文件。--strict 要求四个设计条件下整批收齐概率的保守下界都不低于 0.99。simulation_ready 只表示满足给定仿真约束。capacity、late、unreachable、unsupported_stress 分别表示没找到符合容量、工时、可达性或压力下界的方案。只允许原巡检树上的一条边，端点为节点编号。默认入口不启用额外的细栅格桥接。

## 完整重算

原始数据不随包分发。本地已经下载过输入的用户，把 INPUT_ROOT 换成含 data 和 evidence 的研究根目录，工作目录应为尚不存在的新路径。在 Windows 下输入路径含空格时请用双引号。

    python -B reproduce.py --inputs INPUT_ROOT --work ../replay-01

也可在联网环境下载缺少的公开输入。只有显式提供 --download 才会发起下载。

    python -B reproduce.py --download --work ../replay-02

程序核对包内文件，复制 20 张原图、9 份原始表和计算程序到空白目录，运行 8 步基线、19 步仿真及独立检查。每步单独保存日志，最后生成 replay.json。基线与新结果按文件逐字节比较。运行时间、内存和缓存计时随机器变化，6 份相应输出单列。缓存功能字段仍逐项核对。保持 Python 断言开启，避免 -O。更换系统或库后，若摘要不同，应对照日志、逐表差异与独立检查。输入摘要见 simulation/inputs.sha256 和 evidence/checksums.sha256。

## 核对结果

下列文件均在 simulation/results 内。先看仿真设计，再按问题查表。

- route_summary.csv、route_maps.csv、route_cases.csv 分别是时限与工时汇总、逐图和逐封边结果。diagnosis.csv 是第一轮未采用的阈值策略。routes 内保存三机路径。
- detour_summary.csv、bridge_checks.json 与 bridges 内记录细栅格局部绕行及新增禁区假设。expanded_summary.csv、expanded_maps.csv 和 coverage_audit.json 是无封路的扩巡实验，两组分母不同。
- slot_summary.csv、slot_cases.csv 和 quota_paths 描述回传容量反馈和重新分区。guard_plans.json 与 guard_code_checks.json 记录固定保护设计及编码验算。
- guard_summary.csv 是最终五种信道、同一组随机序列下的多方案对比，guard_cases.csv 是逐例结果。paper 是原路线与固定重复；stage2 是先定路线再编码；stage3 将容量反馈给路线；fixed 在原网格固定保护方案；with_bridge 加入细栅格绕行；strict 要求通过四项设计下界。fit 按封边案例计；done 和 runs 按重复试验计；rate 将未排入也计作失败；conditional 限已排入任务。packet_summary.csv 为前期诊断，种子不同。
- joint_audit.json、dispatch_check.json 和 dispatch_timing.csv 对应联合检查、离线调度器一致性与本机计时。cache_timing.csv 只覆盖较早版本的路线查询。
- fire_summary.csv、fire_by_trial.csv、fire_sensitivity.csv 和 fire_cost.csv 是独立的固定烟感实验。空比例表示该分组没有可复核的正证据。
- simulation/plan.md 记录初始设计。新增的反馈分区、保护码、扩巡和压力场景均为探索性分析。复核分组也来自原论文使用过的资料，不能替代新建筑和独立火情的盲测。

## 数据与许可

- [Fraunhofer IPA 测试地图](https://github.com/ipa320/ipa_coverage_planning/tree/986c18384ed884dadd3bc857cd0c47c13b7d4716/ipa_room_segmentation/common/files/test_maps)的固定提交、逐图地址及 Git 对象标识见 maps.tsv。按每像素 5 cm 建模。
- [NIST 固定烟感公开试验](https://github.com/firemodels/exp/tree/ae8a6fca191222d2c047903bdcf61fb49bfb3f41/NIST_Smoke_Alarms)包括一张触发时标表和八场试验原始记录。另见 [技术报告](https://doi.org/10.6028/NIST.TN.1455)、evidence/evidence.md 和 evidence/license.txt。
- 保留父项目的 LICENSE、NOTICE、THIRD_PARTY_NOTICES.md。天枢原创程序与结果沿用 Apache-2.0。第三方数据与用户另行安装的库适用其原始许可，含 NumPy、OpenCV（https://opencv.org/license/）。本包仅含巡检实验内容。
