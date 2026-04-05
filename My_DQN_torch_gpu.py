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

class ReplayBuffer:
    '''
    经验回放池

    采用双端队列，自动淘汰旧经验
    '''
    def __init__(self, capacity):
        """
        
        """
        self.buffer = deque(maxlen=capacity) # 双端队列，自动淘汰旧经验

    def add(self, game_state, action, reward, next_game_state, done): 
        self.buffer.append((game_state, action, reward, next_game_state, done)) 

    def sample(self, batch_size): 
        transitions = random.sample(self.buffer, batch_size)
        game_state, action, reward, next_game_state, done = zip(*transitions)
        return np.array(game_state), action, reward, np.array(next_game_state), done 

    def size(self): 
        return len(self.buffer)


class QNetwork(torch.nn.Module):
    def __init__(self, game_w, game_h, action_dim):
        super().__init__()
        self.game_w = game_w
        self.game_h = game_h
        self.action_dim = action_dim

        self.conv_game = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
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
            nn.Linear(game_flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATE),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATE),
        )

        self.fc_v = nn.Linear(256, 1)
        self.fc_a = nn.Linear(256, self.action_dim)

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

        # 3、TensorBoard (替代原代码的 tf.summary.FileWriter)
        self.writer = SummaryWriter(self.log_file)

        # 4、加载模型
        if os.path.exists(self.model_path):
            print("model exists, load model\n")
            # 读取旧参数
            pretrained_dict = torch.load(self.model_path)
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
            action = np.random.randint(self.action_dim)
        else:
            # 转为Tensor并加batch和通道维度
            game_tensor = torch.tensor(game_state, dtype=torch.float32).unsqueeze(0).to(self.device)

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
        根据转移字典，更新一次网络。

        参数:
            transition_dict (['states':, 'actions', 'rewards', 'next_states', 'dones']): 转移字典
        """
        # 转为PyTorch张量
        game_states = torch.tensor(transition_dict['game_states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1,1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1,1).to(self.device)
        next_game_states = torch.tensor(transition_dict['next_game_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1,1).to(self.device)
        """view(行数，列数)，重塑张量形状,-1表示自动取值"""
        
        '''正向传播'''
        q_values = self.q_net(game_states).gather(1, actions) # Q值

        # Double DQN计算maxQ值
        max_action = self.q_net(next_game_states).max(1)[1].view(-1, 1)
        max_next_q_values = self.target_q_net(next_game_states).gather(1, max_action)

        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones) # TD误差目标
        
        # if self.count % 100 == 0:
        #     print(f"Q mean: {q_values.mean().item()}, Q max: {q_values.max().item()}, Q min: {q_values.min().item()}")
        #     print(f"Q_target mean: {q_targets.mean().item()}, Q_target max: {q_targets.max().item()}, Q_target min: {q_targets.min().item()}")

        '''反向传播'''
        dqn_loss = torch.mean(self.loss(q_values, q_targets))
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

        return dqn_loss.item()
    
    # ---------------------------
    # 保存模型
    # ---------------------------
    def save_model(self):
        torch.save(self.q_net.state_dict(), self.model_path)
        print("Save to path:", self.model_path)