# -*- coding: utf-8 -*-
"""
Created on Fri Api 3 15:25:06 2026

@author: zhaochongxi
"""

from grabscreen import grab_screen
import cv2
import time
from getkeys import key_check
from My_DQN_torch_gpu import DQN
# import pandas as pd
from restart import restart
# import tensorflow.compat.v1 as tf
import utils
import config

paused = True
# used to stop training

if __name__ == '__main__':

    agent = DQN(config.WIDTH, config.HEIGHT, config.ACTION_SIZE, config.DQN_model_path, config.DQN_log_path)
    agent.epsilon = 0

    # DQN init
    paused = utils.pause_game(paused)
    # paused at the begin

    screen_gray = cv2.cvtColor(grab_screen(config.WINDOW_SIZE),cv2.COLOR_BGR2GRAY)
    blood_window_gray = cv2.cvtColor(grab_screen(config.BLOOD_WINDOW),cv2.COLOR_BGR2GRAY)
    # collect station gray graph
    state = cv2.resize(screen_gray,(config.WIDTH,config.HEIGHT))
    state = utils.preprocess_state(state)
    # change graph to WIDTH * HEIGHT for station input
    boss_blood = utils.boss_blood_count(blood_window_gray)
    self_blood = utils.self_blood_count(blood_window_gray)
    # count init blood

    # used to update target Q network
    done = False
    stop = 0    

    # 用于防止连续帧重复计算reward
    last_time = time.time()
    emergence_break = 0

    hwnd = utils.get_game_window()

    while True:
        
        ''' 当前状态 '''

        print('loop took {} seconds'.format(time.time()-last_time))
        last_time = time.time()
        # get the action by state

        ''' 选择行动 '''
        action = agent.choose_action(state)
        utils.take_action(action)
        # take station then the station change

        ''' 行动结果 '''
        screen_gray = utils.get_main_screen(hwnd)
        # collect station gray graph
        next_state = cv2.resize(screen_gray,(config.WIDTH,config.HEIGHT))
        next_state = utils.preprocess_state(next_state)
        # collect blood gray graph for count self and boss blood
        next_boss_blood = utils.boss_blood_count(utils.get_boss_blood_screen(hwnd))
        next_self_blood = utils.self_blood_count(utils.get_self_blood_screen(hwnd))

        ''' 动作评估 '''
        reward, done, stop, emergence_break = utils.action_judge(boss_blood, next_boss_blood,
                                                           self_blood, next_self_blood,
                                                           stop, emergence_break)

        # get action reward
        if emergence_break == 100:
            # emergence break , save model and paused
            # 遇到紧急情况，保存数据，并且暂停
            print("emergence_break")
            paused = True

        ''' 信息更新 '''
        state = next_state
        boss_blood = next_boss_blood
        self_blood = next_self_blood

        '''重新进行'''
        if done == True:
            restart()
            screen_gray = utils.get_main_screen(hwnd)
            # collect station gray graph
            state = cv2.resize(screen_gray,(config.WIDTH,config.HEIGHT))
            state = utils.preprocess_state(state)
            # change graph to WIDTH * HEIGHT for station input
            boss_blood = utils.boss_blood_count(utils.get_boss_blood_screen(hwnd))
            self_blood = utils.self_blood_count(utils.get_self_blood_screen(hwnd))
            # count init blood

            # used to update target Q network
            done = False
            stop = 0    
        
        ''' 额外交互 '''
        keys = key_check()
        paused = utils.pause_game(paused)
        if 'G' in keys:
            print('stop testing DQN')
            break