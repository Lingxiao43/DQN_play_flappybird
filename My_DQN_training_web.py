import cv2
import time
import base64
import numpy as np
import torch
import gc
from collections import deque
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.edge.service import Service # 新增 Edge 服务包
from selenium.webdriver.edge.options import Options # 新增 Edge 选项包

from My_DQN_torch_gpu import DQN, ReplayBuffer
import config

import os
import sys

import mss

import utils


# 关闭底层C库的stderr输出
if os.name == 'nt':
    # Windows
    import msvcrt
    nul = os.open('nul', os.O_RDWR)
else:
    # Linux/Mac
    nul = os.open('/dev/null', os.O_RDWR)
os.dup2(nul, 2)  # 2是stderr的文件描述符

# 新增的 Web 游戏环境类
class FlappyBirdWebEnv:
    def __init__(self):
        print("开始创建 Edge 浏览器环境...")
        options = webdriver.EdgeOptions()
        # 优化启动参数
        options.add_argument('--disable-gpu')
        options.add_argument('--mute-audio')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        # options.add_argument('--disable-features=XRCompositor,OpenXR,WebXR,WebXRIncubations')
        # options.add_argument('--disable-3d-apis')
        # options.add_argument('--disable-xr-device-consent-prompt-for-testing')
        # 隐藏自动化标志，防止网站检测
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option('useAutomationExtension', False)
        
        # 页面加载策略：只要 DOM 加载完就返回，不等待图片
        options.page_load_strategy = 'eager' 

        self.driver = webdriver.Edge(options=options)
        # 这里设置为 60 秒，给了足够长的时间让网速慢的连接完全加载 HTML 和核心 JS
        self.driver.set_page_load_timeout(60) 
        self.driver.set_window_rect(x=0, y=0, width=800, height=800) # 将窗口固定在屏幕左上角并指定尺寸，供 mss 抓取
        
        try:
            print("正在连接游戏...")
            # 直接访问内部的 game 页面，避免被原网站的外层 iframe（广告或追踪器）干扰
            self.driver.get("https://flappybird.online/game")
        except Exception as e:
            print("页面加载超时或部分资源未加载完毕，尝试强制停止加载...")
            # 停止加载剩余的不必要资源
            self.driver.execute_script("window.stop();")
        
        print("等待游戏网页加载...")
        time.sleep(10)

        # 尝试注入 Hook 获取分数
        # 注意: 不同的基于 HTML5 的 Flappy Bird 实现分数存储不同。
        # 这里拦截 fillText，如果游戏用 fillText 绘制数字，就能抓到。
        # 我们还可以注入全局监听，捕获重置状态。
        hook_script = """
        window.game_score = 0;
        window.is_game_over = false;
        
        // 挂钩 canvas 的 fillText
        const originalFillText = CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText = function(text, x, y, maxWidth) {
            if (!isNaN(parseInt(text))) {
                const newScore = parseInt(text);
                if (newScore !== window.game_score) {
                    window.game_score = newScore;
                    document.title = "FBScore:" + newScore;
                }
            }
            return originalFillText.apply(this, arguments);
        };
        """
        self.driver.execute_script(hook_script)

        # ============ 性能优化核心 ============
        # 1. 缓存截图区域（不需要每帧都去找驱动要坐标）
        window_rect = self.driver.get_window_rect()
        self.monitor = {
            "top": window_rect["y"] + 120,   
            "left": window_rect["x"] + 217,  
            "width": 983 - 217,          
            "height": 1040 - 120
        }
        # 2. 全局只初始化一次 mss 实例
        self.sct = mss.mss()
        # ======================================
        
        
    def get_screen(self):
        # 通过 mss 执行高速底层屏幕抓取，解决 WebGL toDataURL 黑屏问题
        try:
            img_bgra = np.array(self.sct.grab(self.monitor))
            img_gray = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2GRAY)
            return img_gray
        except Exception as e:
            return np.zeros((100, 100), dtype=np.uint8)
            
    def get_score(self):
        try:
            import win32gui
            score_val = [self.last_score] if hasattr(self, 'last_score') else [0]
            def enum_cb(hwnd, _):
                if win32gui.IsWindowVisible(hwnd):
                    title = win32gui.GetWindowText(hwnd)
                    if "FBScore:" in title:
                        try:
                            # 提取 FBScore: 后面的第一个数字块
                            score_str = title.split("FBScore:")[1].split()[0].split("-")[0]
                            score_val[0] = int(score_str)
                        except:
                            pass
            win32gui.EnumWindows(enum_cb, None)
            self.last_score = score_val[0]
            return score_val[0]
        except Exception as e:
            return 0
        
    # def take_action(self, action):
    #     # 动作 1 代表跳跃（鼠标点击画布中心）
    #     if action == 1:
    #         try:
    #             # 找到含有 iframe 的元素，并切换上下文

    #             js_click = """
    #             const canvas = document.querySelector('canvas');
    #             if (canvas) {
    #                 const rect = canvas.getBoundingClientRect();
    #                 const x = rect.left + rect.width * 0.5;
    #                 const y = rect.top + rect.height * 0.5;
    #                 const eventArgs = {clientX: x, clientY: y, bubbles: true, cancelable: true, view: window};
    #                 canvas.dispatchEvent(new MouseEvent('mousedown', eventArgs));
    #                 canvas.dispatchEvent(new MouseEvent('mouseup', eventArgs));
    #             }
    #             """
    #             self.driver.execute_script(js_click)
    #         except Exception as e:
    #             pass
    def take_action(self, action):
        # 动作 1 代表跳跃
        if action == 1:
            try:
                import win32api
                import win32con
                
                # 方案 A：直接模拟按下【空格键】（绝大多数 HTML5 Flappy Bird 都支持空格操作）
                # 这是最快、最稳的方式，都不用移动鼠标
                # win32api.keybd_event(win32con.VK_SPACE, 0, 0, 0)
                # win32api.keybd_event(win32con.VK_SPACE, 0, win32con.KEYEVENTF_KEYUP, 0)
                
                # ------ 如果游戏不支持空格，请注释掉方案A，解开方案B的注释 ------
                # 方案 B：模拟鼠标点击（你的窗口固定在左上角 800x800，中心就是 400,400）
                x, y = 400, 400
                win32api.SetCursorPos((x, y))
                win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, x, y, 0, 0)
                win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, x, y, 0, 0)
                
            except Exception as e:
                pass

    def restart(self):
        try:
            self.driver.refresh()
            time.sleep(5) # 照顾慢网速，多睡一会儿
        except Exception as e:
            # 刷新超时也是同样的道理，忽略后停止加载
            self.driver.execute_script("window.stop();")
            time.sleep(2)
        


        # 页面刷新后，需要重新注入钩子脚本，否则无法抓取分数！
        hook_script = """
        window.game_score = 0;
        window.is_game_over = false;
        
        const originalFillText = CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText = function(text, x, y, maxWidth) {
            if (!isNaN(parseInt(text))) {
                const newScore = parseInt(text);
                if (newScore !== window.game_score) {
                    window.game_score = newScore;
                    document.title = "FBScore:" + newScore;
                }
            }
            return originalFillText.apply(this, arguments);
        };
        """
        self.driver.execute_script(hook_script)
        
        time.sleep(1)
        # 模拟点击 Start 按钮重开 (横向 50%, 纵向 78.571%)
        try:

            js_click_start = """
            const canvas = document.querySelector('canvas');
            if (canvas) {
                const rect = canvas.getBoundingClientRect();
                const x = rect.left + rect.width * 0.5;
                const y = rect.top + rect.height * 0.78571;
                const eventArgs = {clientX: x, clientY: y, bubbles: true, cancelable: true, view: window};
                canvas.dispatchEvent(new MouseEvent('mousedown', eventArgs));
                canvas.dispatchEvent(new MouseEvent('mouseup', eventArgs));
            }
            """
            self.driver.execute_script(js_click_start)
            
            time.sleep(0.5)
        except Exception as e:
            pass

def preprocess_state(state, w, h):
    # 调整大小并归一化
    state = cv2.resize(state, (w, h))
    return np.expand_dims(state, axis=0).astype(np.float32) / 255.0 # 归一化且变为 (1, H, W)

if __name__ == '__main__':
    # 为了兼容你原有的网络结构
    game_w = 83
    game_h = 100

    agent = DQN(game_w, game_h, config.ACTION_SIZE, config.DQN_model_path, config.DQN_log_path)
    replay_buffer = ReplayBuffer(capacity=config.REPLAY_SIZE)
    
    # 实例化 Web 环境
    env = FlappyBirdWebEnv()

    target_fps = 2  # 提高基础帧率，保证响应速度 (原来是5)
    frame_interval = 1.0 / target_fps
    ACTION_SKIP = 1  # 动作跳帧数。60fps 下，每6帧跳1次 = 相当于大脑只跑在 10fps
    
    for i_episode in range(config.EPISODES):
        env.restart()
        
        step_count = 0
        update_count = 0
        done = False
        total_reward = 0
        total_loss = 0
        
        # 帧率统计
        episode_start_time = time.time()
        action_frame_count = 0
        # --- 帧堆叠初始化 ---
        # 获取初始帧
        game_screen_gray = env.get_screen()
        # 预处理后 shape 应该是 [1, H, W]
        single_frame = preprocess_state(game_screen_gray, game_w, game_h)
        
        # 初始化双端队列存储最近4帧
        # 我们用 deque，并将它直接合并成 [4, H, W] 的 game_state
        state_deque = deque([single_frame for _ in range(4)], maxlen=4)
        
        # game_state shape 为 [4, H, W]
        game_state = np.concatenate(list(state_deque), axis=0) 
        
        score = 0
        prev_score = 0
        no_score_change_steps = 0

        pause = False

        while not done:
            pause = utils.pause_game(pause) # 监听暂停键

            start_time = time.time()
            step_count += 1
            
            if step_count % 1000 == 0:
                gc.collect()

            # --- 动作与环境交互 ---
            if step_count % ACTION_SKIP == 0:
                update_count += 1
                action_frame_count += 1
                
                # 1. 选出动作 (0:不动, 1:跳跃)
                # game_state shape 为 [4, H, W]
                action = agent.choose_action(game_state)
                env.take_action(action)
                
                # 2. 获取下一帧
                next_game_screen_gray = env.get_screen()
                # 在每一步获取画面后
                # cv2.imshow("DQN Vision", next_game_screen_gray)
                # cv2.waitKey(1)
                
                # 获取预处理后的下一帧 [1, H, W]
                next_single_frame = preprocess_state(next_game_screen_gray, game_w, game_h)
                
                # 进队产生新的堆叠状态 [4, H, W]
                state_deque.append(next_single_frame)
                next_game_state = np.concatenate(list(state_deque), axis=0)
                
                # 3. 读取 JS 内存里的分数
                current_score = env.get_score()
                
                # --- 奖励计算 ---
                reward = 0
                if current_score > prev_score:
                    reward = 1.0 # 过一个管子给1分
                    print(f"[{i_episode}] 过管子! 当前分数: {current_score}")
                    prev_score = current_score
                    no_score_change_steps = 0
                else:
                    reward = 0.01 # 存活奖励
                    no_score_change_steps += 1
                
                # --- 判断死亡 ---
                # 在 HTML5 画布游戏中，死亡最典型的特征是画面不再滚动（或者弹出了 Game Over 标志）
                # 由于现在帧率很高，相邻两帧可能极为相似，这里降低阈值和增加 update_count 容错
                diff = cv2.absdiff(game_screen_gray, next_game_screen_gray)
                if np.mean(diff) < 0.1 and update_count > target_fps * 2:  # 连续几秒画面没变化，且已经过了前几秒的适应期
                    done = True
                    reward = -1.0 # 死亡惩罚
                    print(f"[{i_episode}] 检测到游戏结束, 结算分数: {current_score}")

                # 4. 存经验池
                replay_buffer.add(game_state, action, reward, next_game_state, done)
                
                # 5. 训练更新
                if replay_buffer.size() > config.MINIMAL_SIZE:
                    b_gs, b_a, b_r, b_ngs, b_d = replay_buffer.sample(config.BATCH_SIZE)
                    transition_dict = {
                        'game_states': b_gs,
                        'actions': b_a,
                        'rewards': b_r,
                        'next_game_states': b_ngs,
                        'dones': b_d
                    }
                    loss = agent.update(transition_dict)
                    total_loss += loss
                
                game_state = next_game_state
                game_screen_gray = next_game_screen_gray
                total_reward += reward

            # 控制循环速度
            # time.sleep(0.01)
            elapsed = time.time() - start_time
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

        # 衰减 epsilon
        agent.epsilon -= (config.INITIAL_EPSILON - config.FINAL_EPSILON) / 500.0
        agent.epsilon = max(config.FINAL_EPSILON, agent.epsilon)
        agent.save_model()
        
        avg_loss = total_loss / update_count if update_count > 0 else 0
        avg_reward = total_reward / update_count if update_count > 0 else 0
        episode_time = time.time() - episode_start_time
        fps = step_count / episode_time if episode_time > 0 else 0
        action_fps = action_frame_count / episode_time if episode_time > 0 else 0
        print(f"第 {i_episode} 轮结束 | 平均奖励: {avg_reward:.4f} | 平均 Loss: {avg_loss:.4f} | Epsilon: {agent.epsilon:.3f}")
        print(f"| 总帧率: {fps:.2f} FPS | 动作帧率: {action_fps:.2f} FPS")
