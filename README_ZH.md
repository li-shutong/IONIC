<div align="center">

<h1>IONIC: Ionospheric One-forward Network<br>with Interpretable Coupling</h1>

**从单历元 GNSS 观测重建三维电离层电子密度场**

[English](README.md) · **简体中文**

<a href="https://li-shutong.github.io/IONIC/"><img src="assets/readme/project.svg" height="36" alt="Project page"></a> <a href="https://li-shutong.github.io/IONIC/#video"><img src="assets/readme/video.svg" height="36" alt="Video · 1:33"></a> <a href="docs/reproduction.md"><img src="assets/readme/protocol.svg" height="36" alt="Reproduction"></a>

<a href="https://li-shutong.github.io/IONIC/#video"><img src="assets/preview.webp" width="100%" alt="IONIC research film · select for full-resolution playback"></a>

</div>

## 研究问题

**单个历元缺失的高度信息，能否从日积月累的观测中学到？** 一条 GNSS 射线只能给出路径上的电子密度积分。当射线交叉角度有限时，不同的垂直剖面可能对应相同的观测值。

IONIC 先用六年的模拟数据学习电子密度剖面的形态先验，再用 2025 年全年的真实观测调整射线到电离层参数的映射。推理时，模型一次前向传播即可重建中国及周边地区 **90–1,000 km** 高度范围内的三维电子密度场，无需逐历元输入背景场或迭代求解。

| 筛选后的 GNSS 观测 | CPU 单次推理 | Swarm RMSE 降幅 | COSMIC-2 IVM RMSE 降幅 |
| :---: | :---: | :---: | :---: |
| **5.935 亿条** | **6.8 ms** | **57.7%** | **61.0%** |

两项降幅均基于独立卫星观测，以 NeQuick 为对照。

## 方法

[![输入、联合监督与五个物理参数](assets/readme/architecture.png)](https://li-shutong.github.io/IONIC/#method)

1. **估计五张二维参数图。** Iono-Trans 通过多头注意力融合 GNSS 射线几何、斜向总电子含量（STEC）、时间和 11 个空间天气变量。
2. **重建垂直剖面。** Iono-Dec 在每个水平网格点上，将 F2 层临界频率 foF2、峰高 hmF2、底侧厚度 B₀、E 层临界频率 foE 和顶侧标高 H₀ 转换为随高度变化的电子密度。
3. **联合利用两类稀疏观测。** 垂测站直接约束 H₀ 之外的四个参数，COSMIC-2 掩星剖面通过切点处的电子密度约束解码结果。微调时固定解码器，两种误差共同更新 Iono-Trans。

## 复现

### 快速核算误差降幅

安装 Git 和 Python 3.8 或更高版本即可，无需第三方 Python 包。

```bash
git clone https://github.com/li-shutong/IONIC.git
cd IONIC
python3 tools/rmse.py
```

默认使用下表中的 RMSE 重新计算降幅。如果已有逐点匹配的预测和观测数据，可按 [CSV 示例](docs/reproduction.md#evaluate-matched-observations) 计算 RMSE。

### 训练与推理

[实验复现指南](docs/reproduction.md) 列出了数据来源、质量控制、按天划分数据集、预训练和微调设置。当前版本包含评估工具、论文图和项目网页。完整复现还需要模型实现、处理后的观测数据、原始日期划分，以及训练权重或重新训练。

## 结果

![300 km 高度上的电子密度日变化](assets/readme/day.png)

*世界时每两小时重建一次。南部电子密度增强带逐渐西移，随后减弱。*

### 电子密度 RMSE

单位为 **10¹¹ electrons m⁻³**，数值越小越好。降幅以 NeQuick 为基准。

| 验证方式 | 观测来源 | NeQuick | IONIC | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 留出剖面 | 垂测 · F2 峰以下 | 3.988 | **1.699** | 57.4% |
| 留出剖面 | COSMIC-2 掩星 · F2 峰以上 | 7.207 | **2.622** | 63.6% |
| 独立仪器 | Swarm | 5.061 | **2.142** | 57.7% |
| 独立仪器 | COSMIC-2 IVM | 6.550 | **2.555** | 61.0% |

前两组验证使用未参与训练的日期。后两组使用独立的沿轨原位测量，其中 COSMIC-2 IVM 与训练使用的掩星剖面来自不同仪器。[查看交互式对比](https://li-shutong.github.io/IONIC/#results)。
