"""
离线学习版
"""

import time
import torch
from My_DQN_torch_gpu import DQN, PrioritizedReplayBuffer
import config

if __name__ == '__main__':
    # 临时覆盖超参数以加速离线学习
    config.LEARNING_RATE = 1e-4  # 离线学习必须用大学习率
    off_batch_size = 1024         # 纯GPU计算，批次加大一倍压榨算力

    print("=== 启动离线精神时光屋 ===")
    
    # 1. 挂载空大脑
    agent = DQN(83, 100, config.ACTION_SIZE, config.DQN_model_path, config.DQN_log_path)
    
    # 2. 挂载旧经验池
    replay_buffer = PrioritizedReplayBuffer(capacity=config.REPLAY_SIZE)
    buffer_save_path = "replay_buffer.pkl"
    replay_buffer.load(buffer_save_path)
    
    if replay_buffer.size() < 1000:
        print("经验池太小或加载失败，无法进行离线训练！")
        exit()

    # 离线训练步数（50000 步大约相当于正常挂机大半天的网络更新次数）
    offline_updates = 50000 
    
    print(f"准备进行 {offline_updates} 次高强度离线回忆...")
    start_time = time.time()
    
    total_loss = 0
    # 纯 GPU 计算循环
    for step in range(1, offline_updates + 1):
        # 1. 直接从经验池抽样（不与环境交互）
        b_gs, b_a, b_r, b_ngs, b_d, indices, weights = replay_buffer.sample(off_batch_size)
        transition_dict = {
            'game_states': b_gs,
            'actions': b_a,
            'rewards': b_r,
            'next_game_states': b_ngs,
            'dones': b_d,
            'weights': weights
        }
        
        # 2. 更新网络（由于你用了PER优先经验回放，虽然死亡数据少，但TD-Error大，会被频繁抽出来重点复习）
        loss, td_errors = agent.update(transition_dict)
        replay_buffer.update_priorities(indices, td_errors)
        
        total_loss += loss
        
        # 3. 打印进度
        if step % 1000 == 0:
            avg_loss = total_loss / 1000
            print(f"离线进度: {step}/{offline_updates} | 近期平均 Loss: {avg_loss:.5f}")
            total_loss = 0

    print(f"=== 离线预训练完成！耗时: {time.time() - start_time:.2f} 秒 ===")
    
    # 4. 保存涅槃重生的大脑
    agent.save_model()
    # 经验池的优先级已经被重新梳理过，也一并保存
    replay_buffer.save(buffer_save_path) 
    print("模型已保存。现在你可以去运行原版的 My_DQN_training_web.py 测试小鸟的功力了！")