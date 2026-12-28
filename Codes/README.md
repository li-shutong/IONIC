# IONIC

IONIC 根据 GNSS STEC 射线，一次前向重建区域三维电子密度。

- **Iono-Trans**：输入射线、世界时和 OMNI 指数，输出五张参数图（foF2、hmF2、B0、H0、foE）。
- **Iono-Dec**：将五张参数图映射为 90–1000 km 电子密度。实测微调阶段冻结该模块，仅更新 Iono-Trans。

计算网格为 83.12–145.68°E、3.55–57.45°N，水平分辨率 100×100，高度范围 90–1000 km。实测微调以垂测约束绝对参数，以掩星约束剖面形态与无站区域。解码器采用 column 结构。

## 环境

```text
pip install -r requirements.txt
```

数据与权重未包含在本仓库中。索取权重请发送邮件至 `shuchangzhang@whu.edu.cn`。

数据根目录由环境变量 `IONIC_DATA` 指定。未设置该变量时，若仓库上三级目录中存在 `COSMIC2` 或 `NeQuick`，则使用该目录；否则使用 `data/`。

数据根目录应包含：

```text
Train/Split/                          仿真划分。每行依次为 stem、TEC 路径、json 路径
TEC/TEC/                              仿真射线文本
NeQuick/Data/                         仿真电子密度体（json 与 ne16）及 drivers.csv
Adap/TEC/CMONOC_TEC_IPP_YYYYMMDD.mat  实测 STEC。无对应 mat 时使用 STEC_YYYYDDD.nc
Adap/TEC/prepared/                    prepare_tec.py 生成的射线 npz
COSMIC2/Orin_Data/                    掩星 ionPrf 日文件
ionosonde/<站名>/                     垂测 SAO
OMNI/data/omni_30min_json/            Kp
OMNI/data/omni_30min/                 omni_hro2_30min_2025*.csv
```

垂测 SAO 路径记录于划分名单。原路径无效时，依次检索 `IONIC_IONOSONDE` 与 `IONIC_DATA/ionosonde`。

实测训练前须先运行 `prepare_tec.py` 与 `split.py`，生成 `Adap/TEC/prepared` 与 `adap/split/{train,val,test}.txt`。

## 训练流程

以下命令均在仓库根目录执行。

1. 预处理实测 STEC

```text
python prepare_tec.py
```

读取 `Adap/TEC` 中的 mat 或 nc 文件，生成 `Adap/TEC/prepared/YYYYMMDD.npz`。已存在的输出予以保留；重新生成时附加 `--overwrite`。

2. 划分实测样本

```text
python split.py
```

以 UTC 日为划分单位，各月按 7:2:1 分配至训练集、验证集与测试集，并剔除 Kp≥5 的时刻。输出为 `adap/split/train.txt`、`val.txt`、`test.txt`。

3. 训练 Iono-Dec

```text
python train_decoder.py --gpu-ids 0,1
```

由仿真电子密度体提取五张参数图，并拟合 90–1000 km 电子密度。输入为 `Train/Split` 与 `NeQuick/Data`。权重保存至 `train/checkpoints/dec/column/best.pt`。

4. 预训练 Iono-Trans

```text
python pretrain.py --gpu-ids 0,1
```

在仿真数据上训练编码器，解码器保持冻结。输入为 `Train/Split`、`TEC/TEC`、`NeQuick/Data` 及上一步得到的解码器权重。输出保存至 `train/checkpoints/link/best.pt`。

5. 实测微调 Iono-Trans

```text
python finetune.py --gpu-ids 0,1
```

以垂测与掩星为监督，解码器保持冻结。输入包括射线、世界时，以及 F10.7、Lyman-α、Vx、Vsw、ASY-D、Ma、Np、Tp、R、AU、|B|。训练自 `train/checkpoints/link/best.pt` 开始，使用联合划分名单。权重保存至 `adap/checkpoints/best.pt`。

6. 测试集评估

```text
python test.py --gpu-ids 0
```

默认加载 `adap/checkpoints/best.pt` 与 `train/checkpoints/dec/column/best.pt`。五参数结果写入 `adap/result.txt`，剖面结果写入 `adap/edp.txt`。

## 恢复训练

预训练与实测微调支持按已完成轮数恢复。例如第 10 轮已完成后：

```text
python pretrain.py --gpu-ids 0,1 --resume-epoch 10
python finetune.py --gpu-ids 0,1 --resume-epoch 10
```

Iono-Dec 训练不提供恢复选项。重新执行预训练或微调前，须先移出对应目录中的 `best.pt`、`last.pt` 与 `history.csv`；上述文件仍在时，程序将终止，以避免覆盖已有权重。
