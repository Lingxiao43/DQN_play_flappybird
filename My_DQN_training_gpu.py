# -*- coding: utf-8 -*-
"""
Created on Fri Api 3 21:10:06 2021

@author: zhaochongxi
"""

from grabscreen import grab_screen
import cv2
import time
from My_DQN_torch_gpu import DQN
from My_DQN_torch_gpu import ReplayBuffer
import My_DQN_torch_gpu
import os
# import pandas as pd
from restart import restart
# import tensorflow.compat.v1 as tf
import utils
import config
from collections import deque # 确保导入了双端队列
import numpy as np
from recognize_digits import get_num_lines
import gc

num_step = 0 # used to save log graph
target_step = 0 # used to update target Q network
paused = True # used to stop training

target_fps = 60  # 提高基础帧率，保证响应速度 (原来是5)
frame_interval = 1.0 / target_fps
ACTION_SKIP = 12  # 动作跳帧数。60fps 下，每12帧跳1次 = 相当于大脑只跑在 5fps


if __name__ == '__main__':

    game_w = int((config.GAME_WINDOW[2] - config.GAME_WINDOW[0]) / 2)
    game_h = int((config.GAME_WINDOW[3] - config.GAME_WINDOW[1]) / 2)

    ''' 1、初始化对象'''
    agent = DQN(game_w, game_h, config.ACTION_SIZE, config.DQN_model_path, config.DQN_log_path)
    replay_buffer = ReplayBuffer(capacity=config.REPLAY_SIZE)
   
    paused = utils.pause_game(paused) # 默认初始暂停

    ''' 2、训练主循环 '''
    for i_episode in range(config.EPISODES):

        '''初始化参数'''
        step_count = 0
        update_count = 0
        # used to update target Q network
        done = False
        total_reward = 0
        total_loss = 0

        ''' 初始化state '''
        game_screen_gray = cv2.cvtColor(grab_screen(config.GAME_WINDOW),cv2.COLOR_BGR2GRAY)
        # # collect state gray graph
        game_state = cv2.resize(game_screen_gray,(game_w,game_h))
        game_state = utils.preprocess_state(game_state)

        reward_num = get_num_lines() # 获取初始分数行数

        # no_change_count = 0 # 用于检测状态不变的情况

        # 初始化一个默认动作，防止第一步没动作
        action = 0

        ''' 训练循环 '''
        while not done:
            start_time = time.time()
            step_count += 1

            '''【高频】每一帧都测生死，保证响应度极高'''
            if utils.is_game_over():
                print("检测到游戏结束！")
                done = True
                break

            '''
            资源回收，防止内存泄漏
            '''
            if step_count % 1000 == 0:
                gc.collect()

            # 3.【低频：大脑思考】只有满足跳帧条件，才进行图像处理、决策和经验存储
            if step_count % ACTION_SKIP == 0:
                update_count += 1
                ''' 选择action，执行action '''
                action = agent.choose_action(game_state, blook_state)
                utils.take_action(action)


                '''获取next_state'''
                next_game_screen_gray = cv2.cvtColor(grab_screen(config.GAME_WINDOW),cv2.COLOR_BGR2GRAY)
                next_game_state = cv2.resize(next_game_screen_gray,(game_w,game_h))
                next_game_state = utils.preprocess_state(next_game_state)

                next_blook_screen_gray = cv2.cvtColor(grab_screen(config.NEXT_BLOOK_WINDOW),cv2.COLOR_BGR2GRAY)
                next_blook_state = cv2.resize(next_blook_screen_gray,(blook_w,blook_h))
                next_blook_state = utils.preprocess_state(next_blook_state)

                

                '''动作评估'''
                next_reward_num = get_num_lines() # 获取下一状态的清理行数
                reward = next_reward_num - reward_num # 计算奖励
                if reward > 0:
                    reward /= 20.0
                    print(f"奖励: {reward}，清理行数: {next_reward_num}")
                
                if done:
                    reward = -5  # 游戏结束惩罚

                reward -= 0.01  # 每一步的时间惩罚，鼓励快速完成
                # if reward == 0:
                #     no_change_count += 1
                # else:
                #     no_change_count = 0
                # if no_change_count >= 100: # 如果状态连续50步没有变化，认为游戏结束
                #     done = True
                # reward, done= utils.action_judge(next_reward_num - reward_num) # 计算奖励
                # get action reward

                '''保存经验'''
                replay_buffer.add(game_state, blook_state, action, reward, next_game_state, next_blook_state, done) # 经验保存
                

                '''跳步采样更新提高帧率'''
                # if replay_buffer.size() > config.MINIMAL_SIZE and step_count % 10 == 0:
                if replay_buffer.size() > config.MINIMAL_SIZE:
                    b_gs, b_bs, b_a, b_r, b_ngs, b_nbs, b_d = replay_buffer.sample(config.BATCH_SIZE)
                    transition_dict = {
                        'game_states': b_gs,
                        'blook_states': b_bs,
                        'actions': b_a,
                        'rewards': b_r,
                        'next_game_states': b_ngs,
                        'next_blook_states': b_nbs,
                        'dones': b_d
                    }
                    loss = agent.update(transition_dict)
                    total_loss += loss
                '''记录信息'''
                game_state = next_game_state
                blook_state = next_blook_state
                reward_num = next_reward_num
                total_reward += reward

            paused = utils.pause_game(paused) # 检测暂停

            elapsed = time.time() - start_time
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
        
        ''' 一个epsidoe完成 '''
        ''' epsilon更新 '''
        agent.epsilon -= (config.INITIAL_EPSILON - config.FINAL_EPSILON) / 5e2
        agent.epsilon = max(config.FINAL_EPSILON, agent.epsilon)

        agent.save_model()
        # save model
        print('episode: ', i_episode, 'Evaluation Average Reward:', total_reward/update_count, 'Evaluation Average Loss:', total_loss/update_count)
        restart() # 重启游戏
        # paused = True # 每轮结束后默认暂停
        