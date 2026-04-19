# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 09:45:04 2020

@author: pang
"""

import numpy as np
import cv2
import time
import os
import subprocess
from selenium import webdriver
from selenium.webdriver.edge.service import Service
from selenium.webdriver.edge.options import Options
import ctypes
import mss  # 新增 mss

# 提升 Windows 计时器精度为 1ms，否则 time.sleep 和 waitKey 的误差极大，会导致严重掉帧
if os.name == 'nt':
    ctypes.windll.winmm.timeBeginPeriod(1)

# 关闭底层C库的stderr输出（参考 My_DQN_training_web.py）
if os.name == 'nt':
    import msvcrt
    nul = os.open('nul', os.O_RDWR)
else:
    nul = os.open('/dev/null', os.O_RDWR)
os.dup2(nul, 2)

if __name__ == '__main__':
    print("开始创建 Edge 浏览器环境...")
    options = webdriver.EdgeOptions()
    options.add_argument('--log-level=3')
    options.add_argument('--silent')
    options.add_argument('--disable-gpu')
    options.add_argument('--mute-audio')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--ignore-certificate-errors')
    options.add_argument('--ignore-ssl-errors')
    options.add_argument('--disable-features=XRCompositor,OpenXR,WebXR,WebXRIncubations')
    options.add_argument('--disable-xr-device-consent-prompt-for-testing')
    
    options.add_experimental_option("excludeSwitches", ["enable-automation", "enable-logging"])
    options.add_experimental_option('useAutomationExtension', False)
    options.page_load_strategy = 'eager' 

    service = Service(log_output=subprocess.DEVNULL)
    driver = webdriver.Edge(service=service, options=options)
    
    driver.set_page_load_timeout(60) 
    driver.set_window_rect(x=0, y=0, width=800, height=800)
    
    try:
        print("正在连接游戏...")
        driver.get("https://flappybird.online/game")
    except Exception as e:
        print("页面加载超时，强制停止加载...")
        driver.execute_script("window.stop();")
    
    print("等待游戏网页加载 10 秒...")
    time.sleep(10)

    # ============ 性能优化核心 ============
    # 计算截图区域 (left, top, right, bottom)
    window_rect = driver.get_window_rect()
    monitor = {
        "top": window_rect["y"] + 120,   
        "left": window_rect["x"] + 217,  
        "width": 983 - 217,          
        "height": 1040 - 120
    }
    # 2. 全局只初始化一次 mss 实例
    sct = mss.mss()
    # ======================================

    
    print(f"截取区域已锁定: {monitor}")
    print("按 Q 键退出测试。")

    from collections import deque
    target_fps = 15
    frame_interval = 1.0 / target_fps
    
    # 用双端队列保存最近的4帧
    recent_frames_color = deque(maxlen=4)
    recent_frames_gray = deque(maxlen=4)

    next_frame_time = time.time()

    episode_start_time = time.time()

    step_count = 0
    
    while True:
        # --- 精确控制 15 FPS 的循环节奏 ---
        sleep_time = next_frame_time - time.time()
        if sleep_time > 0:
            if sleep_time > 0.002:
                time.sleep(sleep_time - 0.002)
            while time.time() < next_frame_time:
                pass
        else:
            next_frame_time = time.time()
            
        next_frame_time += frame_interval
        step_count += 1
        
        # 1. 抓取原图并缩放，极其重要：将后续数组遍历消耗的CPU降维数万倍
        # 这里改用 mss
        img_bgra = np.array(sct.grab(monitor))
        img_bgr = img_bgra[:, :, :3]
        img_bgr_resized = cv2.resize(img_bgr, (83, 100))
        
        # 2. 将通道直接加起来后平均 (获取 R,G,B 各通道加和后除以 3)
        # 用 np.uint16 防止相加溢出算错颜色
        img_avg_resized = (np.sum(img_bgr_resized.astype(np.uint16), axis=2) / 3).astype(np.uint8)
        
        # 进队
        recent_frames_color.append(img_bgr_resized)
        recent_frames_gray.append(img_avg_resized)
        
        # 必须凑够4帧再开始叠加快照
        if len(recent_frames_color) == 4:
            # 彩色 4 帧混合（视觉残留）
            # 我们给较新的帧分配稍高的权重以区分时间线，或者直接像曝光一样均分
            stacked_color = np.zeros_like(img_bgr_resized, dtype=np.float32)
            stacked_gray = np.zeros_like(img_avg_resized, dtype=np.float32)
            
            # 使用时间递增的权重：远处的淡，近处的浓 (0.1, 0.2, 0.3, 0.4) 
            weights = [0.1, 0.2, 0.3, 0.4]
            
            for i in range(4):
                stacked_color += recent_frames_color[i] * weights[i]
                stacked_gray += recent_frames_gray[i].astype(np.float32) * weights[i]
                
            stacked_color = np.clip(stacked_color, 0, 255).astype(np.uint8)
            stacked_gray = np.clip(stacked_gray, 0, 255).astype(np.uint8)

            # 放大显示，方便人眼观察
            view_color = cv2.resize(stacked_color, (332, 400), interpolation=cv2.INTER_NEAREST)
            view_gray = cv2.resize(stacked_gray, (332, 400), interpolation=cv2.INTER_NEAREST)

            # 3. 显示截图
            cv2.imshow('DQN Vision - Color Stacked', view_color)
            cv2.imshow('DQN Vision - Gray Stacked', view_gray)
        
        # 5. 按 Q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    episode_time = time.time() - episode_start_time
    fps = step_count / episode_time if episode_time > 0 else 0
    print(f"| 总帧率: {fps:.2f} FPS")

    print("\n退出测试...")
    driver.quit()
    cv2.destroyAllWindows()
