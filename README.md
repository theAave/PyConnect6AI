## PyConnectAI
这是一个基于python的六子棋项目，包含可视化的界面以及AI对战功能，在此基础上编写了几个简单的AI。

### greedy
* 利用贪心算法，仅估计当前盘面的分数，选择分数最高的落子位置。

### alphabeta
* 利用alpha-beta剪枝算法，搜索一定深度的棋局，选择最优落子位置。
* 利用路的思想进行估值
* 引入置换表和zobrist哈希对搜索速度进行了优化
* 该AI是我先前课程java项目的移植版本，具体可见[Connect6AI](https://github.com/theAave/Connect6AI)

### MCTS

* 利用蒙特卡洛树搜索
* 引入战术层帮助蒙特卡洛树
* 算力不足会极大影响MCTS的效果，这里引入启发式评估进行了简单的优化

### alphabetav3

* alphabeta的优化版本（不要问我为什么没有v2），主要进行了下面的优化
  * `_sync` 时用 `_rebuild_score` 全量算一次，之后 `_do/_undo` 增量维护。
  * 先初步估计单个落点的价值，候选点组合从高价值落点中取得，避免遍历所有候选点组合
  * 浅层近似排序：`depth<=1` 的节点直接用近似分

### DTSS

* 利用双威胁空间搜索
* 利用双威胁的走法快速获得致胜策略

### alphabetav10

* 融合 Alpha-Beta 与 DTSS 的全面重构版本，主要进行了下面的优化
  * 仅构建棋盘内合法的 6 格路（19×19 共 924 条），按 `(黑子数, 白子数)` 分桶增量维护，消除越界窗口的估值误差
  * 基于最小击中集实现零模拟精确威胁分析 `_analyze_threats`，双威胁防守至多 4 组且全搜不截断，避免 DTSS 假必胜误报
  * 健全的 DTSS 算杀：引入 Zobrist 置换表，覆盖 3 路与活二一步成活四的进攻原料，支持单威胁反击与预防性防守
  * 现代 Alpha-Beta 搜索：迭代加深 + 期望窗口 + PVS + LMR + Killer/History 启发 + 静态威胁延伸（Quiescence），超时回滚不污染置换表
  * 引入先手感知的路估值与浅层两子协同走法生成

### nnue

* 在 `alphabetav10` 搜索骨架上引入轻量级增量神经网络评估（NNUE + Alpha-Beta）
  * 将合法 6 格路按 3 进制与镜像对称规范化为 378 种模式，落/撤子时纯整数增量维护模式直方图，结合 18 维全局战术特征送入双视角网络（`96 -> 64 -> 32 -> 1`）
  * 通过 `train_nnue.py` 多进程自对弈与混合对局采样，经自动 Texel 校准后用 PyTorch GPU 训练并导出轻量权重 `connect6/models/nnue_v1.npz`
  * 推理端仅依赖 NumPy（无需导入 PyTorch），兼顾深度算杀与更强的局面判断

### policyab / policynnue

* 在 `alphabetav10`（`policyab`）与 `nnue`（`policynnue`）搜索骨架上引入卷积策略网络引导浅层走法生成与排序（Policy-Guided Alpha-Beta）
  * 策略网络（`connect6/policy_net.py`）仅以棋盘为输入，内部通过卷积精确计算各空点的纯己方/纯对方 m 子路特征，经 6 层 64 通道残差块与 KataGo 式全局池化输出落点分布
  * 采用两阶段两子策略：先预测第一子分布，再对前 8 个候选批量推理第二子条件分布并按联合对数概率排序，仅作用于浅层（默认 `ply <= 2`）的平静与单威胁节点，完整保留原有精确威胁分析、DTSS 算杀与静态延伸
  * 通过 `gen_policy_data.py` 与 `train_policy.py` 从 `alphabetav10`/`nnue` 教师对弈中蒸馏训练（3600 局 / 5.7 万局面，8 重对称增广），导出模型 `connect6/models/policy_v2.pt`
  * 推理端支持 CUDA Graph 加速（单次约 1.3 ms）与按局面哈希缓存，无 PyTorch 或缺少权重时自动退化为原引擎；新增多进程换边评测脚本 `bench_parallel.py`

### 棋力大致排序

* greedy < MCTS < alphabetav3 ≈ alphabeta ≈ DTSS < alphabetav10 ≈ policynnue ≈ nnue < policyab
* 其中alphabeta之后的AI作者就很难战胜了，alphabetav10、nnue 与策略网络引导版本对原有 AI 均有明显优势；在 5s/步多开局换边双循环评测（440 盘）中，policyab 表现最佳（对 alphabetav10 约 +55 Elo，对 nnue 与 policynnue 亦占优），policynnue 受限于轻量 NNUE 的分布外估值误差与单节点开销，整体与 nnue / alphabetav10 接近
