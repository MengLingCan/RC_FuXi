# 项目来源与第三方说明

## ReChorus

本仓库基于 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus) 的源码整理，保留了数据读取、训练与评估模块、模型基类、公共工具及 SASRec、TiSASRec、GRU4Rec 三个基线。课程项目调整了入口和模型列表，增加了 FuXi 接口与数据处理脚本。

ReChorus 代码的版权声明及 MIT 许可全文见 [LICENSE.ReChorus](LICENSE.ReChorus)。该文件仅说明 ReChorus 部分的许可。

## FuXi-Alpha

模型设计依据 Yufei Ye 等人的论文 [FuXi-alpha: Scaling Recommendation Model with Feature Interaction Enhanced Transformer](https://doi.org/10.1145/3701716.3715448)，WWW Companion 2025，557–566 页。

本项目参照 [FuXi-alpha 参考实现](https://github.com/USTC-StarTeam/FuXi-alpha) 中的 `generative_recommenders/modeling/sequential/fuxi.py` 与 MovieLens 配置，在 ReChorus 中用稠密 PyTorch 张量实现多通道注意力和多阶段前馈网络。参考工程基于 Meta 的 [generative-recommenders](https://github.com/facebookresearch/generative-recommenders)。

本地参考工程根目录未附独立的许可文件。本仓库不对 FuXi-alpha 或其上游组件另行授予许可。

## 实验数据

感谢 GroupLens 提供 [MovieLens](https://grouplens.org/datasets/movielens/) 数据，以及 ReChorus 提供 Amazon Grocery and Gourmet Food 的预处理划分。数据由使用者从原始来源获取，使用时请遵循相应的数据使用与引用要求。
