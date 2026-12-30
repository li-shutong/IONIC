<div align="center">

<h1>IONIC: Ionospheric One-forward Network<br>with Interpretable Coupling</h1>

基于单历元 GNSS 观测的三维电离层层析成像

[English](README.md) · **简体中文**

<a href="https://li-shutong.github.io/IONIC/zh.html?v=3"><img src="assets/readme/project.svg" height="34" alt="项目主页"></a> <a href="Codes"><img src="assets/readme/code.svg" height="34" alt="源代码"></a> <a href="https://li-shutong.github.io/IONIC/zh.html?v=3#video"><img src="assets/readme/video.svg" height="34" alt="视频（1 分 33 秒）"></a> <a href="#复现"><img src="assets/readme/protocol.svg" height="34" alt="复现指南"></a>

<a href="https://li-shutong.github.io/IONIC/zh.html?v=3#video"><img src="assets/preview.webp" width="720" alt="IONIC 研究视频预览，点击查看高清版"></a>

</div>

## 研究问题

GNSS 射线观测反映的是沿路径积分的总电子含量。不同的电子密度垂直剖面，可能对应相同的积分值。**IONIC 从长期数据中学习空间先验**，训练分为六年 NeQuick 模拟数据上的预训练和 2025 年实测数据上的微调。全年筛选后共保留 5.935 亿条 GNSS 观测。

给定单个历元的观测，IONIC 即可重建中国及周边地区 90–1,000 km 高度范围内的三维电子密度场。一次前向传播在 **CPU 上约需 6.8 ms**，无需在推理时显式输入背景场或逐历元迭代求解。

## 方法

[![从 GNSS 射线到五张参数图，再到三维电子密度场](assets/readme/method.png)](assets/readme/method.png)

*IONIC 推理流程示意图。图中省略了时间和空间天气输入。*

1. **估计五张二维参数图。** Iono-Trans 通过多头注意力融合 GNSS 射线几何、斜向总电子含量（STEC）、时间和 11 个空间天气变量。
2. **重建垂直剖面。** Iono-Dec 将每个水平网格点的五个参数转换为电子密度随高度变化的剖面。这五个参数分别是 F2 层临界频率 foF2、峰高 hmF2、底侧厚度 B₀、顶侧标高 H₀ 和 E 层临界频率 foE。

微调时，两类稀疏观测共同约束同一组参数图。垂测站直接提供 H₀ 之外的四个参数，COSMIC-2 无线电掩星（RO）剖面通过切点处的电子密度间接约束参数。固定 Iono-Dec 后，两种误差共同更新 Iono-Trans。

## 结果

### IONIC 重现经典电离层物理现象

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <a href="https://li-shutong.github.io/IONIC/zh.html#northern-crest"><img src="assets/readme/northern-crest.webp" width="480" alt="赤道喷泉效应与电离异常北峰的演化，00–10 UT"><br>喷泉效应</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://li-shutong.github.io/IONIC/zh.html#westward-shift"><img src="assets/readme/westward-shift.webp" width="480" alt="电子密度增强区向西移动, 03–12 UT"><br>高密度区西移</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://li-shutong.github.io/IONIC/zh.html#evening-descent"><img src="assets/readme/evening-descent.webp" width="480" alt="日落后 F 层峰高下降, 08–17 UT"><br>F 层峰高下降</a>
    </td>
  </tr>
</table>

### 基于观测数据的重建精度验证

电子密度均方根误差（RMSE）的单位为 **10¹¹ m⁻³**。降幅以 NeQuick 为基准。

| 观测来源 | NeQuick | IONIC | 降幅 |
| :--- | ---: | ---: | ---: |
| 垂测 · F2 峰以下 | 3.988 | **1.699** | 57.4% |
| COSMIC-2 掩星 · F2 峰以上 | 7.207 | **2.622** | 63.6% |
| Swarm · 原位观测 | 5.061 | **2.142** | 57.7% |
| COSMIC-2 IVM · 原位观测 | 6.550 | **2.555** | 61.0% |

前两行是按整日留出的测试剖面。后两行使用 Swarm 和 COSMIC-2 离子速度计（IVM）的独立沿轨观测。在本项目根目录运行 <code>python3 Codes/tools/rmse.py</code> 可核算各项降幅。

<details>
<summary>查看 300 km 高度的电子密度日变化</summary>

![300 km 高度的 12 张电子密度分布图](assets/readme/day.png)

*按世界时每两小时取样一次。电子密度增强带逐渐西移，随后减弱。*

</details>

## 复现

### CPU 前向测试

[模型源代码](Codes) 和验证脚本已包含在本仓库中。请使用 Bash 和 Python 3.12，在空目录中运行以下命令，安装依赖并检查模型输出。测试使用 32 条模拟射线和随机权重，检查输出维度和数值有效性。

```bash
git clone --depth 1 https://github.com/li-shutong/IONIC.git
cd IONIC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Codes/requirements.txt
python Codes/tools/check_forward.py Codes
```

```text
maps: (1, 5, 100, 100)
density: (1, 100, 100, 100)
```

### 训练和评估

数据来源、目录结构以及[代码默认值与实验设置的差异](README.md#release-defaults-and-study-settings)见[实验复现指南](README.md#reproduction)。代码仓库未附观测数据和训练权重。可联系 [shuchangzhang@whu.edu.cn](mailto:shuchangzhang@whu.edu.cn) 索取权重。

<details>
<summary>查看训练和评估命令</summary>

按[数据目录说明](Codes/README.md)设置 <code>IONIC_DATA</code> 并准备好输入文件后，在执行 CPU 测试时使用的目录中运行以下命令。若已放置两个训练好的权重文件，可跳过中间三条训练命令。

```bash
cd Codes
python prepare_tec.py
python split.py --seed 42

python train_decoder.py --gpu-ids 0,1
python pretrain.py --gpu-ids 0,1
python finetune.py --gpu-ids 0,1

python test.py --gpu-ids 0
```

测试将五参数指标写入 <code>adap/result.txt</code>，剖面指标写入 <code>adap/edp.txt</code>。Swarm 和 IVM 验证还需单独进行沿轨匹配。

</details>

[项目主页](https://li-shutong.github.io/IONIC/zh.html?v=3) · [源代码](Codes) · [数据与复现](README.md#reproduction) · [素材来源](https://github.com/li-shutong/IONIC/blob/gh-pages/docs/site.md)
