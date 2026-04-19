"""
函数工具
"""
import numpy as np
import time
import directkeys
from getkeys import key_check
import win32gui  # 新增：用于找窗口
import config
import cv2
from grabscreen import grab_screen

def pause_game(paused):
    """
    按下 T 暂停游戏
    """
    keys = key_check() # 读取输入
    if '\\' in keys: # 读取到T时翻转暂停状态
        if paused: # paused == True
            paused = False
            print('start game')
            time.sleep(1)
        else:
            paused = True
            print('pause game')
            time.sleep(1)
    
    # 用于保持暂停
    if paused:
        print('paused')
        while True:
            keys = key_check()
            # pauses game and can get annoying.
            if '\\' in keys:
                if paused:
                    paused = False
                    print('start game')
                    time.sleep(1)
                    break
                else:
                    paused = True
                    time.sleep(1)
    return paused

def is_game_over(threshold=0.7):
    """
    检查END_WINDOW区域的第一行像素，黑色比例大于threshold则判定为游戏结束。
    threshold: 比例阈值（0~1），如0.3表示30%
    返回: True/False
    """
    img = grab_screen(config.END_WINDOW)
    # 转灰度
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 只取第一行
    first_row = gray[0]
    # 二值化，黑色为1，其它为0
    _, binary = cv2.threshold(first_row, 80, 1, cv2.THRESH_BINARY_INV)
    black_ratio = np.mean(binary)
    # print(f"黑色比例: {black_ratio:.2f}")
    return black_ratio > threshold

def take_action(action):
    '''
    采取行动，和游戏交互

    参数:
        action(int)：动作编号
    '''
    if action == 0:     # n_choose
        pass
    elif action == 1:
        directkeys.press_up() # 上转
    elif action == 2:
        directkeys.press_left() # 左转
    elif action == 3:
        directkeys.press_right() # 右转
    # elif action == 4:
    #     directkeys.press_down() # 防御


def action_judge(clear_num):
    '''
    动作评分
    '''
    reward = 0
    if clear_num == 0:
        reward = 0
    elif clear_num == 1:
        reward = 1
    elif clear_num == 2:
        reward = 3
    elif clear_num == 3:
        reward = 9
    elif clear_num == 4:
        reward = 27

    done = False
    return reward, done

def preprocess_state(state_gray_img):
    """
    专门用来把原始灰度图转换成 DQN 需要的标准格式
    
    输入:
        state_gray_img: (HEIGHT, WIDTH) 的 numpy 灰度图 (0-255)
    
    输出:
        processed_state: (C, H, W) 的 numpy 数组 (0.0-2.0)，直接符合 PyTorch 输入要求
    """
    # # 1. 增加通道维度：(H, W) -> (H, W, 1)
    state = np.expand_dims(state_gray_img, axis=-1)
    
    # # 2. 调整维度顺序：(H, W, C) -> (C, H, W)
    state = state.transpose(2, 0, 1)
    
    # 3. 归一化：[0, 255] -> [0.0, 2.0]
    state = state.astype(np.float32) * 2.0 / 255.0
    
    return state

if __name__ == "__main__":
    # 测试pause_game函数
    paused = True
    while True:
        paused = pause_game(paused)
        if not paused:
            print("游戏正在运行...")
        else:
            print("游戏已暂停。")
        time.sleep(1)