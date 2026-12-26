# 机器学习课程大作业 · 在 ReChorus 中复现 FuXi-Alpha

本项目研究序列推荐中的下一物品预测。我们在 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus) 中实现了 [FuXi-Alpha](https://doi.org/10.1145/3701716.3715448) 的核心结构，并在 MovieLens-1M 和 Amazon Grocery and Gourmet Food 上与 SASRec、TiSASRec、GRU4Rec 进行比较。四个模型共用数据读取、训练和评估流程。

**快速开始**　安装依赖后，任选一个数据集完成准备，再运行下方的单轮训练示例。首次训练无需预训练权重。仓库不包含数据集、权重或实验输出。

## 1. 安装环境

以下命令在仓库根目录执行，使用 Bash 和 CPython 3.10。完整实验建议使用支持 CUDA 的 Linux 机器。

```bash
conda create -n fuxi python=3.10 -y
conda activate fuxi
python -m pip install -r requirements.txt
python -m pip check
python main.py --help
```

使用 GPU 时，先确认已安装与驱动兼容的 PyTorch CUDA 版本，并检查设备是否可用。

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

若最后一项为 `False`，请先检查 PyTorch 安装与驱动。程序也支持通过 `--gpu ''` 指定 CPU，完整训练耗时较长。

## 2. 准备数据

### 方案 A · Grocery

从 [ReChorus 的 Grocery 数据目录](https://github.com/THUwangcy/ReChorus/tree/master/data/Grocery_and_Gourmet_Food) 下载已划分的 `train.csv`、`dev.csv`、`test.csv`，放入 `data/Grocery_and_Gourmet_Food/`。四个序列模型均无需物品元数据。

若已有 ReChorus 源码，可直接复制这三个文件。以下示例假设上游目录与本仓库同级。

```bash
mkdir -p data/Grocery_and_Gourmet_Food
cp -n ../ReChorus-master/data/Grocery_and_Gourmet_Food/{train,dev,test}.csv data/Grocery_and_Gourmet_Food/
```

可选的只读检查会统计数据规模、历史可见性和负例质量。

```bash
python audit_grocery.py data/Grocery_and_Gourmet_Food
```

课程所用划分中部分候选列表含重复负例，因此检查可能返回 `REVIEW`（退出码 1）。请查看 `issues` 字段。课程实验保留原候选及其顺序，未去重或重新采样。

### 方案 B · MovieLens-1M

从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 获取 `ml-1m.zip`，在仓库根目录执行以下命令。示例假设压缩包位于当前用户的下载目录。

```bash
mkdir -p data/MovieLens_1M
unzip -n "$HOME/Downloads/ml-1m.zip" -d data/MovieLens_1M
python preprocess_movielens.py --utc-offset 8
```

脚本读取 `data/MovieLens_1M/ml-1m/ratings.dat`，将评分不低于 4 的记录视为正例，反复过滤交互不足 5 次的用户和物品，再按时间划分训练、验证和测试集。脚本会在 `data/MovieLens_1M/` 生成三份 CSV 和 ID 映射，遇到已有输出会停止。仅需检查时可加 `--check-only`，临时生成的划分会在检查后清理。

两个数据集的 CSV 均以制表符分隔，训练集至少包含 `user_id`、`item_id`、`time`，验证集和测试集另含 `neg_items`。用户和物品 ID 从 1 开始，0 用于序列补齐。

## 3. 启动训练与评估

以下示例在 Grocery 上训练 FuXi 一轮。先在 `nvidia-smi` 中确认可用的物理卡号，再设置 `gpu`。如已准备 MovieLens-1M，将 `dataset` 改为 `MovieLens_1M` 即可。每次执行整段命令都会创建独立的输出目录。

```bash
gpu=0
dataset=Grocery_and_Gourmet_Food
mkdir -p "results/$dataset/FuXi"
run_dir=$(mktemp -d "results/$dataset/FuXi/H20-S10-XXXXXX") &&
python main.py --model_name FuXi --dataset "$dataset" --path data \
  --gpu "$gpu" --epoch 1 --batch_size 16 --eval_batch_size 16 --num_workers 0 \
  --history_max 20 --score_scale 10 --random_seed 0 --regenerate 1 \
  --log_file "$run_dir/train.log" --model_path "$run_dir/model.pt" \
  --save_final_results 1
```

训练结束后，查看日志中的 `Dev  After Training` 与 `Test After Training`。开头的 `Test Before Training` 是训练或加载权重前的初始评估。

| 输出路径 | 内容 |
| --- | --- |
| `$run_dir/train.log` | 训练损失、逐轮验证、最佳轮次和最终指标 |
| `$run_dir/model.pt` | 按验证集 NDCG@5 保存的模型权重 |
| `$run_dir/train/rec-FuXi-{dev,test}.csv` | 验证集和测试集的推荐列表与分数 |
| `data/<数据集>/SeqReader.pkl` | 读取器缓存，替换数据后用 `--regenerate 1` 重建 |

**仅评估已有权重**　保留相同的数据集、模型结构和 `--model_path`，在训练命令中加入 `--load 1 --train 0`，并将 `--log_file` 改为 `"$run_dir/eval.log"`。此时应复用已有运行目录，跳过创建新目录的步骤。

## 4. 复现实验设置

每个数据集包含四组 FuXi 配置和三个基线，共 14 组运行。将单轮示例的 `--epoch` 改为 `100` 可使用课程实验的最大训练轮数。各组使用 Adam、学习率 0.001、批大小 16、单个训练负例、随机种子 0，早停参数为 10。

| FuXi 配置 | `--history_max` | `--score_scale` | 比较目的 |
| --- | ---: | ---: | --- |
| H200-S1 | 200 | 1 | 默认配置 |
| H20-S1 | 20 | 1 | 缩短历史 |
| H200-S10 | 200 | 10 | 提高训练分数倍率 |
| H20-S10 | 20 | 10 | 同时调整两项 |

运行其他 FuXi 配置时，请同步修改示例中的目录前缀和两个参数。`history_max` 同时决定历史截断长度、位置表大小和语义通道的缩放分母。`score_scale` 只在计算 BPR 损失前放大分数，评估与导出仍使用余弦分数。

以下命令串行运行三个基线。请先设置上例中的 `dataset` 和 `gpu`。

```bash
for model in SASRec TiSASRec GRU4Rec; do
  mkdir -p "results/$dataset/$model"
  run_dir=$(mktemp -d "results/$dataset/$model/run-XXXXXX") || break
  python main.py --model_name "$model" --dataset "$dataset" --path data \
    --gpu "$gpu" --epoch 100 --batch_size 16 --eval_batch_size 16 --num_workers 0 \
    --random_seed 0 --regenerate 1 --save_final_results 1 \
    --log_file "$run_dir/train.log" --model_path "$run_dir/model.pt" || break
done
```

每个样本在一个正例和 99 个负例位置中排序，报告 HR 和 NDCG（K = 5、10、20、50）。最佳训练轮次和 FuXi 配置均按验证集 NDCG@5 选择，测试集用于最终比较。单次随机种子实验无法估计不同训练种子之间的波动。

## 5. 实现与复现范围

| 文件 | 功能 |
| --- | --- |
| [main.py](main.py) | 解析参数，组织数据读取、训练、加载与评估 |
| [SeqReader.py](helpers/SeqReader.py) · [BaseModel.py](models/BaseModel.py) | 按时间构造历史前缀，完成截断、补齐与负采样 |
| [FuXi.py](models/sequential/FuXi.py) | 物品与位置嵌入、序列编码、候选打分和损失缩放 |
| [fuxi_layers.py](models/sequential/fuxi_layers.py) | 自适应多通道自注意力（AMS）和多阶段前馈网络（MFFN） |
| [BaseRunner.py](helpers/BaseRunner.py) | 优化、早停、权重保存与排名指标计算 |

FuXi 分别聚合语义、相对位置和时间间隔信息，经门控与两阶段前馈网络融合，使用最后一个有效历史位置预测下一物品。实现采用稠密 PyTorch 张量，无需 FBGEMM。

本项目复现模型核心结构，采用 ReChorus 的前缀监督、BPR 损失和采样候选评估。原参考工程使用逐位置监督、采样 Softmax 和全物品检索，两套协议下的指标不能直接比较。来源与许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
