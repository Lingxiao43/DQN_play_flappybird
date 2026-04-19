# Flappy Bird Web RL Agent (基于 DQN 的网页版像素级强化学习)

本项目是一个使用深度强化学习（Deep Reinforcement Learning）来通关在线网页版 Flappy Bird 的人工智能项目。
与直接读取游戏内存状态的传统方法不同，本智能体**完全依赖屏幕像素（Vision-based）**作为输入，并直接模拟人类鼠标点击网页进行操作，实现了端到端的“感知-决策-动作”闭环。

## 🌟 核心特性与技术亮点

### 1. 先进的 DQN 算法架构
本项目在经典的 Nature DQN 基础上进行了多项前沿改进，以加速收敛并提高游玩表现：
* **Double DQN**: 解耦动作选择与策略评估，有效缓解传统 DQN 对 Q 值的过高估计问题。
* **Dueling DQN**: 采用优势函数双分支网络结构 `V + (A - A.mean)`，在不需要特定动作的情境下也能更好估算环境状态本身的价值。
* **优先经验回放 (Prioritized Experience Replay, PER)**: 根据 TD-Error 为经验样本分配不同权重，让模型更频繁地复习“出乎意料”的关键教训（如撞柱死亡瞬间）。
* **Huber Loss (Smooth L1) & 梯度裁剪**: 保证网络在遇到极大奖励/惩罚时的更新稳定性。

### 2. 极致性能的 Web 环境交互层
为解决传统 Selenium/DOM 带来的极高延迟，本项目重构了环境交互机制，实现了 0 阻塞高帧率运行：
* **多线程异步计分**: 开设独立后台守护线程，通过底层 JS 对象（而非 DOM 元素）以毫秒级速度轮询当前存活状态与得分，彻底消除主线程网络 I/O 阻塞。
* **MSS 极速显存抓轨**: 抛弃低效的 `WebGL toDataURL`，利用 `mss` 直接从屏幕固定区域截取原始像素矩阵。
* **CDP 无头物理点击**: 调取 Chrome DevTools Protocol 模拟底层鼠标事件，不占用系统真实鼠标焦点，不干扰用户正常工作。

### 3. 工程健壮性与防作废机制
* **原子级模型安全保存**: 通过 `.tmp` 临时文件中转机制配合 `os.replace` 的系统级原子操作，彻底杜绝了因意外断电或 `Ctrl+C` 强退导致的 `save_model.pth` 文件损坏（0kb 现象）。
* **网络抖动容错**: 环境重置（Restart）时严格检测 Canvas 元素挂载状态，一旦遭遇网络断线将自动进入紧急冻结与数据保存流程。
* **Offline RL (离线预训练) 兼容**: 支持纯离线读取历史 `replay_buffer.pkl` 进行经验榨取，避免由于模型盲目探索导致高价值经验池被低质量“死亡数据”污染。

## 📂 项目结构

```text
├── My_DQN_training_web.py  # 在线训练主入口（包含 Web 环境定义、帧堆叠、主循环）
├── My_DQN_torch_gpu.py     # 深度学习模型核心（各种网络结构、优先经验池、反向传播逻辑）
├── config.py               # 超参数配置中心（学习率、贪心率、Batch大小等）
├── offline_pretrain.py     # 纯离线训练脚本（用于无交互榨取历史经验）
├── utils.py                # 工具函数（如监听暂停键等辅助操作）
├── replay_buffer.pkl       # 序列化的历史经验样本池
└── save_model.pth          # PyTorch 训练权重文件
```

## 🧠 状态表示与动作空间

* **状态 (State)**: 提取屏幕图像并灰度化、压缩至 83 × 100 分辨率。为了让图像包含“速度”和“运动轨迹”等满足马尔可夫决策过程（MDP）必要条件的信息，采用 `deque` 实现连续 **4 帧堆叠 (Frame Stacking)** 作为网络单次输入。
* **动作 (Action)**: 
  * `0`: 不做任何操作 (Do Nothing)
  * `1`: 触发跳跃 (Jump)
* **奖励 (Reward)**: 存活 `0.0`，越过一根柱子 `+10.0`，物理碰撞死亡 `-10.0`。

## 🚀 快速开始

### 依赖环境
```bash
pip install torch torchvision              # PyTorch 深度学习框架
pip install selenium mss opencv-python     # 网页自动化与图像处理
pip install tensorboard                    # 可视化监控
```

### 运行训练
启动在线交互学习程序，会自动打开 Edge 浏览器并开始挂机训练：
```bash
python My_DQN_training_web.py
```
*(提示：挂机过程中可随时按下 `Ctrl+C`，程序会捕捉中断信号并在安全保存模型和经验池后退出)*

### 监控训练指标
利用 TensorBoard 实时查看 Loss 下降趋势和通关分数（使用 `Time (Wall)` 横坐标模式可避免数据点重叠）：
```bash
tensorboard --logdir=logs_gpu/ --samples_per_plugin scalar=0
```

## 📝 阶段性总结与展望
在这个项目中，我们验证了深度学习在极其有限的先验知识下，仅凭探索即能理解重力与障碍物之间的长期关系。由于直接引入了 4 帧重叠，模型巧妙地避开了从静态像素解码“姿态特征”的困难，直观地掌握了动态运动学原理。