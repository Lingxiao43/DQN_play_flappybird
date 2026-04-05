# -*- coding: utf-8 -*-
"""
Created on Sat Jul  4 18:31:36 2020

@author: pang
"""
"""
重启游戏
"""
import directkeys
import time

def restart():
    print("死,restart")
    time.sleep(5)
    directkeys.press_space() # 按空格开始新游戏
    time.sleep(0.2)
    print("开始新一轮")
  
if __name__ == "__main__":  
    restart()