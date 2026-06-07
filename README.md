# deep-learning-log-detection

1 项目背景

随着分布式系统规模不断扩大，系统运行过程中会产生大量日志。日志记录了服务启动、请求处理、数据块读写、网络通信、异常报错等信息，是系统运维、故障定位和安全分析的重要依据。但是在真实生产环境中，日志规模大、模板重复多、异常样本占比低，人工检查日志不仅效率低，而且容易遗漏关键异常。

本项目围绕 HDFS 分布式文件系统日志，完成一个日志异常检测实验系统。项目目标不是简单判断单条日志是否异常，而是以 HDFS 的 block id 为单位，将同一个数据块相关日志聚合为一条事件轨迹，然后判断该轨迹是否异常。因此，本项目本质上是一个基于日志序列和统计特征的二分类任务：正常轨迹记为 0，异常轨迹记为 1。



2 项目目标

本项目主要完成以下工作：

1\.	对 HDFS 日志数据进行读取、清洗、特征构造和训练/验证/测试集划分。

2\.	构造多种日志特征，包括模板 ID 序列、事件频次、时间间隔和整体 latency。

3\.	实现并比较四类模型：Frequency MLP、Manual RNN、LSTM Baseline 和 Fusion Model。

4\.	使用准确率、精确率、召回率、F1、ROC-AUC、PR-AUC 和混淆矩阵评价模型效果。

5\.	进行消融实验，分析不同特征分支对融合模型的贡献。

6\.	进行不同训练比例下的鲁棒性实验，观察模型在训练数据减少时的表现。

7\.	统计推理速度，评估模型是否具备较高的实际部署效率。

8\.	生成实验表格、训练/验证 loss 曲线和最终报告。

&#x20;

3 数据集说明

本项目使用 HDFS\_v1 日志数据集。项目中主要使用已经预处理好的结构化文件进行训练，同时额外使用 Drain 对原始日志进行小规模解析演示。

主要数据文件如下：

文件	作用

dataset/HDFS\_v1/preprocessed/

Event\_traces.csv	每个 block 的模板序列，即 E1、E2 等事件模板组成的轨迹

dataset/HDFS\_v1/preprocessed/

Event\_occurrence\_matrix.csv	每个 block 对应的事件频次向量

dataset/HDFS\_v1/preprocessed/

anomaly\_label.csv	每个 block 的正常/异常标签

dataset/HDFS\_v1/HDFS.log	原始 HDFS 日志，用于 Drain 解析演示

outputs/processed/hdfs\_processed.npz	本项目训练、验证、测试直接使用的处理后数据文件

hdfs\_processed.npz 是训练阶段真正读取的数据集文件。它不是原始日志，而是由预处理流程生成的压缩数据包，内部包含：

字段	含义

event\_sequences	模板 ID 序列，padding 后长度为 50

time\_intervals	相邻事件之间的时间间隔序列

event\_counts	29 维事件频次向量

latency	单个 block 轨迹的整体持续时间

labels	正常/异常标签

train\_idx、val\_idx、test\_idx	训练、验证、测试索引

使用Drain 解析并不是本项目主训练流程的数据来源。主训练使用LogHub 官网已经整理好的模板轨迹和标签；Drain 部分主要用于展示“原始日志如何解析为模板”的过程，满足日志解析流程展示和可解释性需求。



4 数据规模与类别分布

本项目共包含 575,061 条 block 级日志轨迹。其中正常样本 558,223 条，异常样本 16,838 条，异常占比约为 2.93%。可以看出，该任务存在明显类别不平衡问题。



主要复现命令

创建虚拟环境logdemo，执行pip install -r requirements.txt安装所需的环境。

以下命令是训练四个主模型，每个训练脚本都会依次完成训练、验证和测试。训练阶段使用训练集更新模型参数；每个 epoch 后在验证集上计算指标，并选择验证集 F1 最优的 checkpoint；训练结束后加载该最佳 checkpoint，在测试集上进行最终评估。

python experiments/02\_train\_frequency\_mlp.py --epochs 15 --batch-size 2048

python experiments/03\_train\_manual\_rnn.py --epochs 15 --batch-size 1024

python experiments/04\_train\_lstm.py --epochs 15 --batch-size 1024

python experiments/05\_train\_fusion.py --epochs 15 --batch-size 1024



