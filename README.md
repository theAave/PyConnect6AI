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



### 棋力大致排序

* greedy < MCTS < alphabeta < DTSS ≈ alphabetav3
* 其中alphabeta之后的AI作者就很难战胜了
