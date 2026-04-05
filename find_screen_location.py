# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 09:45:04 2020

@author: pang
"""

import numpy as np
from PIL import ImageGrab
import cv2
import time
import grabscreen
import os
import win32gui  # 新增：用于找窗口
import config
import utils
from grabscreen import grab_screen
from recognize_digits import get_num_lines

if __name__ == '__main__':
    # 2. 倒计时准备
    wait_time = 3
    for i in list(range(wait_time))[::-1]:
        print(f"请切换到游戏窗口... {i+1}")
        time.sleep(1)


    last_time = time.time()
    report_time = time.time()

    
    while(True):

        #printscreen = np.array(ImageGrab.grab(bbox=(window_size)))
        #printscreen_numpy = np.array(printscreen_pil.getdata(),dtype='uint8')\
        #.reshape((printscreen_pil.size[1],printscreen_pil.size[0],3))
        #pil格式耗时太长
        

        game_screen_gray = cv2.cvtColor(grab_screen(config.GAME_WINDOW),cv2.COLOR_BGR2GRAY)
        blook_screen_gray = cv2.cvtColor(grab_screen(config.NEXT_BLOOK_WINDOW),cv2.COLOR_BGR2GRAY)
        score_screen = grab_screen(config.CLEAN_WINDOW)

        num = get_num_lines() # 获取当前清理行数
        if time.time() - report_time > 1: # 每1秒报告一次
            print(f"当前清理行数: {num}")
            report_time = time.time()

         # 6. 显示截图（用于调试坐标）
        # cv2.imshow('Game Window (Press Q to quit)', game_screen_gray)
        # cv2.imshow('Next Block Window (Press Q to quit)', blook_screen_gray)
        # cv2.imshow('Score Window (Press Q to quit)', score_screen)

        
        # 7. 帧率统计
        # print('loop took {} seconds'.format(time.time()-last_time))
        last_time = time.time()
        
        # 8. 按Q退出
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cv2.waitKey()# 视频结束后，按任意键退出
    cv2.destroyAllWindows()
