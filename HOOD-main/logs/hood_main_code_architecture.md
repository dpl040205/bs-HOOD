# HOOD-main 模型代码架构分析（全文件功能清单）

> 项目：`HOOD: Hierarchical Graphs for Generalized Modelling of Clothing Dynamics`
>
> 本文档目标：从工程结构层面梳理 `HOOD-main` 中模型相关代码，并给出**逐文件功能说明**，便于快速定位训练/推理/数据/损失/工具链。

---

## 1. 总体架构（模块化）

HOOD 使用配置驱动的模块化设计，核心由 4 大可插拔模块组成（见 `RepoIntro.md`）：

1. `datasets/`：构建 PyG `HeteroData/Batch` 图数据（cloth + obstacle）
2. `models/`：图网络模型（输入图构造 + 核心 GNN 编解码）
3. `runners/`：训练循环、rollout 推理、优化器调度
4. `criterions/`：物理损失项（惯性、重力、摩擦、碰撞、拉伸/弯曲能量）

入口脚本 `train.py` 通过 `utils.arguments` 按配置动态加载模块。

---

## 2. 顶层文件

- `.gitignore`：Git 忽略规则。
- `LICENSE`：开源许可。
- `README.md`：项目总说明、安装、数据组织、训练/推理入口。
- `RepoIntro.md`：仓库模块设计说明（配置驱动 + 模块接口约定）。
- `hood.yml`：Conda 环境依赖。
- `train.py`：训练主入口（加载配置/模块、恢复 checkpoint、迭代 epoch）。
- `Training.ipynb`：训练流程示例 notebook。
- `Inference.ipynb`：常规推理示例 notebook。
- `Inference_from_any_pose.ipynb`：任意初始姿态/网格序列推理示例。
- `ValidationSequences.ipynb`：验证序列生成与评估示例。

---

## 3. `configs/`（实验配置）

### 3.1 主配置
- `configs/cvpr.yaml`：CVPR 版本主训练配置（runner/model/dataset/criterions 全量参数）。
- `configs/postcvpr.yaml`：post-CVPR 版本主训练配置（重构后训练设置）。

### 3.2 baseline 配置
- `configs/cvpr_baselines/fine15.yaml`：Fine15 baseline 配置（较浅消息传递）。
- `configs/cvpr_baselines/fine48.yaml`：Fine48 baseline 配置（更深消息传递）。

### 3.3 辅助配置
- `configs/aux/from_any_pose.yaml`：从任意姿态进行推理/处理的辅助配置。
- `configs/aux/metrics.yaml`：指标计算相关配置。
- `configs/aux/comparisons.yaml`：模型/方法对比评估配置。

---

## 4. `datasets/`（图数据构建）

- `datasets/README.md`：说明 PyG `HeteroData` 中节点/边组织方式、`wholeseq` 语义、batch_size 限制。
- `datasets/cvpr.py`：CVPR 数据集实现；从 SMPL 参数生成 cloth/body 顶点、构建 mesh/coarse 边、添加噪声与标签。
- `datasets/postcvpr.py`：重构版数据流水线（拆分为 `VertexBuilder/GarmentBuilder/BodyBuilder/SequenceLoader`），可读性更强。
- `datasets/from_any_pose.py`：从任意姿态或外部序列构建推理所需数据样本（推理专用 dataset）。

---

## 5. `models/`（模型定义）

### 5.1 顶层模型（输入图特征构建 + 调用 core）
- `models/cvpr.py`：CVPR 模型包装器；
  - 构建 node/edge 特征（速度、法线、材质参数、层级嵌入等）
  - 动态构建 cloth-obstacle 世界边
  - 归一化 + 前向推理 + 积分得到下一帧位置。
- `models/postcvpr.py`：post-CVPR 模型包装器；与 `cvpr.py` 类似，但配置与接口更统一，注释更完整。
- `models/baselines.py`：baseline 模型包装器（无/弱层级结构版本）。
- `models/networks.py`：基础 `MLP` 组件（供 core GNN 的编码器/处理器/解码器复用）。

### 5.2 `models/core/`（核心图网络）
- `models/core/base.py`：消息传递基类 `BaseBlock`；封装边更新、聚合、节点更新等通用逻辑。
- `models/core/cvpr.py`：CVPR 核心 EPD（Encode-Process-Decode）图网络；固定层级处理流程（下采样/上采样块）。
- `models/core/postcvpr.py`：post-CVPR 核心 EPD；支持架构字符串定义层级处理顺序，灵活性更高。
- `models/core/baselines.py`：baseline 核心图网络（更简化的 message passing 结构）。

---

## 6. `runners/`（训练与 rollout 控制）

- `runners/cvpr.py`：CVPR runner；训练 step、rollout 验证、材质采样、碰撞预处理、优化器调度。
- `runners/postcvpr.py`：post-CVPR runner；重构后的训练/验证逻辑（含 `SampleCollector`、`CollisionPreprocessor`、`RandomMaterial` 等组件协作）。
- `runners/baselines.py`：baseline runner；与 CVPR runner 类似但适配 baseline 模型。
- `runners/from_any_pose.py`：任意姿态输入下的推理 runner（通常用于 inference 管线）。

### 6.1 `runners/utils/`
- `runners/utils/collector.py`：时序样本收集与 step 间状态拼接（prev/pos/target/timestep/velocity）。
- `runners/utils/collision.py`：碰撞预处理器（推前处理/修正初始交叉）。
- `runners/utils/material.py`：随机材质采样与写回 sample（密度、拉梅参数、弯曲系数等）。

---

## 7. `criterions/`（损失与物理约束）

### 7.1 CVPR 损失
- `criterions/cvpr/inertia.py`：惯性项。
- `criterions/cvpr/gravitational_energy.py`：重力势能项。
- `criterions/cvpr/friction_energy.py`：摩擦项。
- `criterions/cvpr/collision_penalty.py`：碰撞惩罚项。
- `criterions/cvpr/mataug/stretching_energy.py`：拉伸能量项。
- `criterions/cvpr/mataug/bending_energy.py`：弯曲能量项。

### 7.2 post-CVPR 损失
- `criterions/postcvpr/inertia.py`：惯性项（post-CVPR 版本）。
- `criterions/postcvpr/gravitational_energy.py`：重力项（post-CVPR 版本）。
- `criterions/postcvpr/friction_energy.py`：摩擦项（post-CVPR 版本）。
- `criterions/postcvpr/collision_penalty.py`：碰撞惩罚项（post-CVPR 版本）。
- `criterions/postcvpr/mataug/stretching_energy.py`：拉伸能量（post-CVPR 版本）。
- `criterions/postcvpr/mataug/bending_energy.py`：弯曲能量（post-CVPR 版本）。

### 7.3 辅助评估
- `criterions/aux/collision_metrics.py`：碰撞相关评估指标（非训练主损失）。

---

## 8. `utils/`（基础工具与物理/几何功能）

- `utils/arguments.py`：配置解析 + 动态模块导入 + 统一实例化入口。
- `utils/defaults.py`：环境变量与默认路径管理（`HOOD_PROJECT/HOOD_DATA`）。
- `utils/dataloader.py`：PyTorch dataloader 封装模块。
- `utils/datasets.py`：数据集辅助函数（服装字典加载、转换等）。
- `utils/data_making.py`：数据预处理/数据生产相关工具。
- `utils/common.py`：通用函数（图字段写入、gather、随机采样、checkpoint 等）。
- `utils/connectivity.py`：邻接关系计算（含距离阈值/kNN 型连接）。
- `utils/coarse.py`：层级 coarse 边构建。
- `utils/normalization.py`：特征归一化器（运行时统计 + inverse）。
- `utils/cloth_and_material.py`：布料物理参数、法线、质量等核心工具集合。
- `utils/garment_smpl.py`：Garment-SMPL 相关封装（根据 SMPL 参数生成服装顶点）。
- `utils/lbs.py`：线性混合蒙皮（LBS）相关计算。
- `utils/mesh_creation.py`：网格构建/处理工具。
- `utils/metrics.py`：指标计算函数。
- `utils/validation.py`：验证流程相关工具函数。
- `utils/make_comparison.py`：对比实验结果生成/汇总工具。
- `utils/show.py`：可视化辅助。
- `utils/imgui.ini`：可视化工具的 UI 配置文件（非核心代码）。

---

## 9. 关键数据流（训练时）

1. `train.py` 启动，`utils.arguments.load_params/create_modules` 按 `configs/*.yaml` 构建 dataset/model/runner/criterions。
2. `datasets/*.py` 生成 `HeteroData`：
   - 节点：`cloth` / `obstacle`
   - 边：`mesh_edge`、`coarse_edgeX`（数据侧）+ `world_edge`（模型前向动态添加）。
3. `runners/*.py` 组织 roll step：
   - 采样材质与时间步
   - 处理初始碰撞
   - 调用 `models/*.py` 前向。
4. `models/*.py`：
   - 构造并归一化 node/edge features
   - 调用 `models/core/*.py` 做消息传递
   - 输出加速度并积分得到 `pred_pos`。
5. `criterions/*` 计算各损失项求和，runner 完成反传和优化。

---

## 10. 架构关系速记

- **配置驱动**：核心通过 YAML 选择具体实现（cvpr/postcvpr/baseline）。
- **图表示统一**：全部围绕 PyG `HeteroData`，cloth/body 双节点域。
- **物理先验 + 学习融合**：损失函数中显式包含惯性/重力/摩擦/碰撞/弹性能量。
- **层级图推理**：通过 coarse edges 与上下采样块实现多尺度消息传递。

---

## 11. 备注

- 本文档聚焦“**文件职责与架构关系**”；若你需要，我可以再生成一版：
  1) 按“训练入口 -> runner -> model -> core -> criterion”画**调用链**；
  2) 按函数级别给出每个关键文件的“输入/输出张量形状表”；
  3) 给出“想改一个新损失/新数据集/新网络层时应修改哪些文件”的改造指引。
