"""
参数文件

包含：
    Replay_Buffer超参数
    DQN超参数
    训练参数
    游戏参数

"""
# config.py
import torch

# Replay_Buffer超参数
REPLAY_SIZE = 100000
MINIMAL_SIZE = 20000  # 增大经验池最小采样数

# DQN参数
GAMMA = 0.99
INITIAL_EPSILON = 0.05
FINAL_EPSILON = 0.01
LEARNING_RATE = 1e-4
TARGET_UPDATE = 600  # 按步数更新目标网络
DROPOUT_RATE = 0.0
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# 训练参数
BATCH_SIZE = 128  # 提升批次大小

# 游戏参数
# WIDTH = 100  # 压缩后
# HEIGHT = 300 # 压缩后
ACTION_SIZE = 2
EPISODES = 80000

DQN_model_path = "model_gpu_5"
DQN_log_path = "logs_gpu/"
