# -*- coding: utf-8 -*-
"""
Created on Friday April 3 00:05:20 2026

@author: zhaochongxi
"""

import gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import random
from collections import deque
import numpy as np
import os
import config

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.pos = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.max_priority = 1.0

    def add(self, game_state, action, reward, next_game_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append((game_state, action, reward, next_game_state, done))
        else:
            self.buffer[self.pos] = (game_state, action, reward, next_game_state, done)
        # 用最大的优先级初始化新加入的经验，确保刚发生的事必被拿出来复习
        self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        current_size = len(self.buffer)
        prios = self.priorities[:current_size]
        probs = prios ** self.alpha # 根据优先级计算采样概率，alpha控制优先级的影响程度，0为均匀采样，越大越倾向于高优先级
        probs /= probs.sum() # 归一化为概率分布
        
        # 按照 TD-Error 决定的概率进行非均匀采样
        indices = np.random.choice(current_size, batch_size, p=probs, replace=False)
        transitions = [self.buffer[idx] for idx in indices]
        game_state, action, reward, next_game_state, done = zip(*transitions)
        
        # 计算重要性采样权重 (Importance Sampling Weights)
        weights = (current_size * probs[indices]) ** (-beta) # beta控制权重的补偿程度，0为不补偿，越大越补偿
        weights /= weights.max()
        
        return np.array(game_state), action, reward, np.array(next_game_state), done, indices, np.array(weights, dtype=np.float32)

    def update_priorities(self, indices, td_errors):
        for idx, err in zip(indices, td_errors):
            prio = abs(err) + 1e-5 # 给予基础优先级防零
            self.priorities[idx] = prio
            self.max_priority = max(self.max_priority, prio)

    def size(self):
        return len(self.buffer)

    def save(self, file_path):
        import pickle
        try:
            with open(file_path, 'wb') as f:
                pickle.dump({'buffer': self.buffer, 'pos': self.pos, 'priorities': self.priorities[:len(self.buffer)]}, f)
            print(f"优先经验池已保存至: {file_path}，当前大小: {self.size()}")
        except Exception as e:
            print(f"保存经验池失败: {e}")

    def load(self, file_path):
        import pickle
        import os
        if os.path.exists(file_path):
            try:
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                    self.buffer = data.get('buffer', [])
                    self.pos = data.get('pos', 0)
                    loaded_prios = data.get('priorities', [])
                    self.priorities[:len(loaded_prios)] = loaded_prios
                print(f"成功加载优先经验池: {file_path}，当前大小: {self.size()}")
            except Exception as e:
                print(f"优先经验池格式可能不兼容或加载失败，从零开始！({e})")
        else:
            print(f"经验池文件不存在，将从零开始收集数据。")

class QNetwork(torch.nn.Module):
    def __init__(self, game_w, game_h, action_dim):
        super().__init__()
        self.game_w = game_w
        self.game_h = game_h
        self.action_dim = action_dim

        self.conv_game = nn.Sequential(
            # 采用 Nature DQN 经典的无池化网络结构（通过大卷积核+大步长降维）
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )


        # 展平维度
        # flatten_input_dim = int((state_w / 4) * (state_h / 4) * 64)
        # flatten_input_dim = int((self.state_w // 4) * (self.state_h // 4) * 64)
        # 动态计算展平维度（兼容任意分辨率）
        with torch.no_grad():
            test_game = torch.randn(1, 4, self.game_w, self.game_h)
            game_out = self.conv_game(test_game)
            game_flatten_dim = game_out.numel() // game_out.shape[0]


        ''' 全连接层 '''
        self.fc_layers = nn.Sequential(
            nn.Linear(game_flatten_dim, 256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATE),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATE)
        )

        self.fc_v = nn.Linear(128, 1)
        self.fc_a = nn.Linear(128, self.action_dim)

        self._init_weights() # 初始化权重

    def _init_weights(self):
        """用截断正态分布初始化权重，偏置初始化未0.01"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                # nn.init.trunc_normal_(m.weight, std=0.001)
                # Kaiming初始化更适合ReLU，替代过小的trunc_normal
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0.01)
        
    def forward(self, state_game):
        game_features = self.conv_game(state_game)

        # 展平特征
        game_features = game_features.flatten(1)
        
        # 通过全连接层
        x = self.fc_layers(game_features)
        v = self.fc_v(x)
        a = self.fc_a(x)
        return v + (a - a.mean(dim=1, keepdim=True)) # Dueling DQN结构

class DQN():
    """
    DQN算法的智能体

    方法：
        take_action(state)：输入一个状态，用epsilon贪心选择一个动作
        update(transition_dict)：输入一组转移字典，更新一次网络
        save_model()：保存模型到本地

    """
    def __init__(self, game_width, game_height, action_space, model_file, log_file):

        ''' QNetwork网络参数 '''
        self.state_dim = game_width * game_height
        self.game_w = game_width
        self.game_h = game_height
        self.action_dim = action_space

        '''训练'''
        self.gamma = config.GAMMA
        self.epsilon = config.INITIAL_EPSILON
        self.count = 0 # 计时器，用于更新目标网络
        self.target_update = config.TARGET_UPDATE

        '''运行设备'''
        self.device = config.DEVICE

        '''保存路径'''
        self.model_path = os.path.join(model_file, "save_model.pth") # 后缀改为pth
        self.model_file = model_file
        self.log_file = log_file

        # 新增：确保模型保存目录存在
        if not os.path.exists(self.model_file):
            os.makedirs(self.model_file)
        

        # --- Pytorch核心替换区 ---
        # 1、实例化当前目标网络
        self.q_net = QNetwork(self.game_w, self.game_h, self.action_dim).to(self.device)
        self.target_q_net = QNetwork(self.game_w, self.game_h, self.action_dim).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_q_net.eval() # 设置为评估模式

        # 2、定义损失函数和优化器
        self.loss = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=config.LEARNING_RATE) # 使用Adam优化器

        # 3、加载模型
        if os.path.exists(self.model_path):
            print("model exists, load model\n")
            # 读取旧参数
            checkpoint = torch.load(self.model_path)
            print(f"成功加载模型文件: {self.model_path}，包含键: {list(checkpoint.keys())}")

            # --- 新增：判断是否是包含 epsilon 的新格式 ---
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                pretrained_dict = checkpoint['model_state_dict']
                self.epsilon = checkpoint.get('epsilon', self.epsilon)
                self.count = checkpoint.get('count', self.count)
                print(f"成功恢复保存的 Epsilon: {self.epsilon:.6f}, 已训练步数: {self.count}")
            else:
                pretrained_dict = checkpoint # 兼容旧版本只有权重的情况

            model_dict = self.q_net.state_dict()
            
            # 将旧参数中与当前网络结构匹配的参数筛选出来
            # 这样如果最后一层 action_dim 变了，它就会被过滤掉，使用新初始化的随机权重
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
            
            # 更新当前网络的参数
            model_dict.update(pretrained_dict)
            self.q_net.load_state_dict(model_dict)
            
            self.target_q_net.load_state_dict(self.q_net.state_dict())
            print(f"成功加载匹配的预训练层: {list(pretrained_dict.keys())}")
        else:
            print("model don't exists, create new one\n")

        # 4、TensorBoard (替代原代码的 tf.summary.FileWriter)
        # 将初始化延后到记载好 self.count 后，利用 purge_step 实现接着上一次断点记录，防止覆盖
        self.writer = SummaryWriter(self.log_file, purge_step=self.count if self.count > 0 else None)

    # ---------------
    # 动作选择
    # ---------------
    def choose_action(self, game_state):
        """
        根据当前状态，利用 epsilon-贪婪策略选择一个动作。

        参数:
            game_state (array): 主游戏画面，shape=[H, W] 或 [1, H, W]

        返回:
            action (int): 选择执行的动作编号。
        """
        if np.random.random() < self.epsilon:
            # action = np.random.randint(self.action_dim)
            # 90%概率不跳(0)，10%概率跳(1)。让小鸟在探索期呈现出自然的抛物线跌落，而不是火箭升空
            action = 1 if np.random.random() < 0.115 else 0 
        else:
            # 转为Tensor并加batch和通道维度。此时从uint8转换为float32并归一化
            game_tensor = torch.tensor(game_state, dtype=torch.float32).unsqueeze(0).to(self.device) / 255.0

            self.q_net.eval()
            with torch.no_grad():
                action = self.q_net(game_tensor).argmax().item()
            self.q_net.train()
        return action

    # -------------
    # 网络一次更新
    # -------------
    def update(self, transition_dict):
        """
        根据转移字典，更新一次网络。带优先级重要性采样。
        """
        # 解析传入权重
        weights = torch.tensor(transition_dict['weights'], dtype=torch.float).view(-1,1).to(self.device)
        
        # 转为PyTorch张量，仅在这里真正占用到显存并转化为 float32 归一化
        game_states = torch.tensor(transition_dict['game_states'], dtype=torch.float).to(self.device) / 255.0
        actions = torch.tensor(transition_dict['actions']).view(-1,1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1,1).to(self.device)
        next_game_states = torch.tensor(transition_dict['next_game_states'], dtype=torch.float).to(self.device) / 255.0
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1,1).to(self.device)
        
        '''正向传播'''
        q_values = self.q_net(game_states).gather(1, actions) # Q值

        # Double DQN计算maxQ值
        with torch.no_grad():
            max_action = self.q_net(next_game_states).max(1)[1].view(-1, 1)
            max_next_q_values = self.target_q_net(next_game_states).gather(1, max_action)
            q_targets = rewards + self.gamma * max_next_q_values * (1 - dones) # TD误差目标

        '''反向传播'''
        # 计算 TD误差 并带权重计算 Loss
        td_errors = q_targets - q_values
        #dqn_loss = torch.mean(weights * (td_errors ** 2))
        # 使用 Smooth L1 Loss 并带入 PER 的权重
        # reduction='none' 保证它返回对应每个 batch 样本的独立 loss，不自动求平均
        smooth_l1 = nn.functional.smooth_l1_loss(q_values, q_targets, reduction='none')
        dqn_loss = torch.mean(weights * smooth_l1)
        
        self.optimizer.zero_grad() # 清除梯度
        dqn_loss.backward() # 反向传播更新参数
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=4.0)  # 新增梯度裁剪
        self.optimizer.step() # 实际更新参数

        self.count += 1 # 计数

        # 更新目标网络
        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        # TensorBoard 记录
        if self.count % 20 == 0:
            self.writer.add_scalar('loss', dqn_loss.item(), self.count)
            # 【新增】：记录当前 Batch 的平均 Q 值和最大 Q 值
            self.writer.add_scalar('Q_value/mean', q_values.mean().item(), self.count)
            self.writer.add_scalar('Q_value/max', q_values.max().item(), self.count)

        return dqn_loss.item(), td_errors.detach().cpu().numpy().flatten()
    

    # ---------------------------
    # 保存模型
    # ---------------------------
    def save_model(self):
        # 打包保存网络参数、epsilon以及更新步数
        save_dict = {
            'model_state_dict': self.q_net.state_dict(),
            'epsilon': self.epsilon,
            'count': self.count
        }
        
        # 【防损坏安全保存法】
        import os
        temp_path = self.model_path + ".tmp"
        # 1. 先安全写入临时文件
        torch.save(save_dict, temp_path)
        # 2. 写入成功后，瞬间替换原文件（此操作在系统底层是不可分割的“原子操作”，即使替换瞬间断电也不会损坏原文件）
        os.replace(temp_path, self.model_path) 
        
        print(f"Save to path: {self.model_path} | 当前 Epsilon: {self.epsilon:.6f} | 已训练步数: {self.count}")