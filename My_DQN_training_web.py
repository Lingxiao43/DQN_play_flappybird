"""
主程序
"""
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

from My_DQN_torch_gpu import DQN, PrioritizedReplayBuffer
import config

import os
import sys
import subprocess

import mss

import utils

import ctypes
if os.name == 'nt':
    ctypes.windll.winmm.timeBeginPeriod(1) # 提升 Windows 计时器精度为 1ms


# # 关闭底层C库的stderr输出
# if os.name == 'nt':
#     # Windows
#     import msvcrt
#     nul = os.open('nul', os.O_RDWR)
# else:
#     # Linux/Mac
#     nul = os.open('/dev/null', os.O_RDWR)
# os.dup2(nul, 2)  # 2是stderr的文件描述符

# 新增的 Web 游戏环境类
class FlappyBirdWebEnv:
    def __init__(self):
        print("开始创建 Edge 浏览器环境...")
        options = webdriver.EdgeOptions()
        # 优化启动参数
        options.add_argument('--log-level=3') # 屏蔽严重级别以下的绝大部分 Chromium 内部日志
        options.add_argument('--silent')      # 静默模式
        # options.add_argument('--disable-gpu')
        options.add_argument('--mute-audio')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument('--ignore-certificate-errors') # 忽略证书错误，阻止SSL报错
        options.add_argument('--ignore-ssl-errors')
        options.add_argument('--disable-features=XRCompositor,OpenXR,WebXR,WebXRIncubations') # 直接关掉 OpenXR 和 WebXR，防止刷屏
        options.add_argument('--disable-xr-device-consent-prompt-for-testing')
        
        # 隐藏自动化标志，并彻底禁用 Chromium 内部的日志级联动（屏蔽 DevTools listening... 和大多数底层 ERROR）
        options.add_experimental_option("excludeSwitches", ["enable-automation", "enable-logging"])
        options.add_experimental_option('useAutomationExtension', False)
        
        # 页面加载策略：只要 DOM 加载完就返回，不等待图片
        options.page_load_strategy = 'eager' 

        # 将底层驱动的全部输出定向到黑洞，彻底剥夺其打印终端的权限
        service = Service(log_output=subprocess.DEVNULL)
        self.driver = webdriver.Edge(service=service, options=options)
        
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
        time.sleep(30)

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

        # 3. 开启后台多线程，负责与浏览器的异步通信，0毫秒阻塞主线程！
        import threading
        self.score_lock = threading.Lock()
        self.current_state_cache = {"score": 0, "done": False}
        self.is_running = True
        self.score_thread = threading.Thread(target=self._score_updater, daemon=True)
        self.score_thread.start()

    def _score_updater(self):
        js_code = """
        const app = window.pc ? (window.pc.app || window.pc.Application.getApplication()) : null;
        let result = {score: 0, done: false};
        if (app && app.root) {
            const scriptComp = app.root.findComponents("script").find(c => c.game);
            if (scriptComp && scriptComp.game) {
                result.score = scriptComp.game.score;
            }
            // 通过读取底层 JS 对象属性判断游戏是否结束
            let bird = app.root.findByName("Bird");
            if (bird && bird.script && bird.script.bird) {
                if (bird.script.bird.state === 'dead') {
                    result.done = true; // 彻底切断画面变化延迟：引擎层面宣告死亡
                }
            }
            
            let gameOver = app.root.findByName("Game Over Screen");
            if (gameOver && gameOver.enabled) {
                result.done = true;
            }
        }
        return result;
        """
        while self.is_running:
            # 尝试获取锁，不阻塞（防止和 restart 等阶段的 Selenium 操作冲突）
            if self.score_lock.acquire(blocking=False):
                try:
                    state = self.driver.execute_script(js_code)
                    if state is not None:
                        self.current_state_cache = state
                except Exception:
                    pass
                finally:
                    self.score_lock.release()
            # 出让 CPU 并在后台稍作睡眠，大约保持几十次的轮询
            time.sleep(0.01)
        
        
    def get_screen(self):
        # 通过 mss 执行高速底层屏幕抓取，解决 WebGL toDataURL 黑屏问题
        try:
            img_bgra = np.array(self.sct.grab(self.monitor))
            img_gray = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2GRAY)
            return img_gray
        except Exception as e:
            return np.zeros((100, 100), dtype=np.uint8)
            
    def get_score(self):
        # 极速返回后台多线程已经查好的缓存分数，彻底切断 DOM I/O 阻塞
        return self.current_state_cache.get("score", 0)

    def is_done(self):
        # 通过 JS 对象极速返回真正的死亡判定
        return self.current_state_cache.get("done", False)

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
    # def take_action(self, action):
    #     # 动作 1 代表跳跃
    #     if action == 1:
    #         try:
    #             import win32api
    #             import win32con
                
    #             # 方案 A：直接模拟按下【空格键】（绝大多数 HTML5 Flappy Bird 都支持空格操作）
    #             # 这是最快、最稳的方式，都不用移动鼠标
    #             # win32api.keybd_event(win32con.VK_SPACE, 0, 0, 0)
    #             # win32api.keybd_event(win32con.VK_SPACE, 0, win32con.KEYEVENTF_KEYUP, 0)
                
    #             # ------ 如果游戏不支持空格，请注释掉方案A，解开方案B的注释 ------
    #             # 方案 B：模拟鼠标点击（你的窗口固定在左上角 800x800，中心就是 400,400）
    #             x, y = 100, 400
    #             win32api.SetCursorPos((x, y))
    #             win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, x, y, 0, 0)
    #             win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, x, y, 0, 0)
                
    #         except Exception as e:
    #             pass

    def take_action(self, action):
        # 动作 1 代表跳跃、
        if action == 1:
            try:
                # 使用底层 CDP 协议向网页内核发送虚拟鼠标点击
                # 这种方式不会移动你真实的鼠标，也不会占用你的系统焦点！
                
                # 假设点击游戏画面某处（相对浏览器页面内容坐标即可，不需要屏幕绝对坐标）
                # 这里设为 (100, 400)
                click_x = 100
                click_y = 400 
                
                # 模拟由于按下左键
                self.driver.execute_cdp_cmd('Input.dispatchMouseEvent', {
                    'type': 'mousePressed',
                    'x': click_x,
                    'y': click_y,
                    'button': 'left',
                    'clickCount': 1
                })
                # 模拟松开左键
                self.driver.execute_cdp_cmd('Input.dispatchMouseEvent', {
                    'type': 'mouseReleased',
                    'x': click_x,
                    'y': click_y,
                    'button': 'left',
                    'clickCount': 1
                })
            except Exception as e:
                pass

    def restart(self):
        # 让后台的分数请求线程不要来干扰重启时的重新连线，加锁
        with self.score_lock:
            self.current_state_cache = {"score": 0, "done": False} # 将计分清零
            try:
                self.driver.refresh()
                #time.sleep(1) # 照顾慢网速，多睡一会儿
            except Exception as e:
                # # 刷新超时也是同样的道理，忽略后停止加载
                # self.driver.execute_script("window.stop();")
                # time.sleep(2)
                #  # 抛出异常，不再执行 window.stop 强行学习垃圾数据
                raise RuntimeError(f"浏览器刷新网络超时: {e}")
            
            # 【新增】安全检查：若无 canvas 证明网页根本没刷出来（断网或错误页）
            canvas_exists = self.driver.execute_script("return !!document.querySelector('canvas');")
            if not canvas_exists:
                raise RuntimeError("未检测到游戏画面，游戏网页加载失败！")
            
            # time.sleep(1)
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
    return np.expand_dims(state, axis=0) # 保持 uint8 格式不转 float32，可骤减 75% 内存与磁盘空间

if __name__ == '__main__':
    # 为了兼容你原有的网络结构
    game_w = 83
    game_h = 100

    agent = DQN(game_w, game_h, config.ACTION_SIZE, config.DQN_model_path, config.DQN_log_path)
    replay_buffer = PrioritizedReplayBuffer(capacity=config.REPLAY_SIZE)
    buffer_save_path = "replay_buffer.pkl"
    replay_buffer.load(buffer_save_path)
    
    # 实例化 Web 环境
    env = FlappyBirdWebEnv()

    target_fps = 15  # 目标帧率锁定在 ~15帧。这对于 DQN 感知重力已经非常平滑（DeepMind 原版 Atari 也是 15 FPS）
    frame_interval = 1.0 / target_fps
    ACTION_SKIP = 1  # 取消跳帧休眠！让每一次循环都变为有效的运算+动作帧，成倍提高动作密集度
    
    # === 紧急保存拦截器 ===
    import signal
    def exit_handler(sig, frame):
        print("\n[中断] 检测到程序停止信号 (Ctrl+C)，开始强制保存！")
        try:
            agent.save_model()
            replay_buffer.save(buffer_save_path)
            print(">>> 安全保存完毕，可以退出。 <<<")
        except Exception as e:
            print("保存失败:", e)
        finally:
            sys.exit(0)
    signal.signal(signal.SIGINT, exit_handler)

    total_score_count = 0 # 我用于观察训练情况的变量，非算法核心
    
    print("训练开始！按 Ctrl+C 随时可以安全中断并保存当前模型与经验池。")
    for i_episode in range(config.EPISODES):
        # 【新增】：捕获 restart 过程中的极其危险网络超时情况
        try:
            env.restart()
        except RuntimeError as e:
            print(f"\n[网络错误中断] {e}")
            print(">>> 检测到网络或画面掉线，正在紧急保存经验池和模型... <<<")
            
            # 由于可能未获得任何步数记录，可以稍微容错
            try:
                agent.save_model()
                replay_buffer.save(buffer_save_path)
            except Exception as se:
                print(f"紧急保存出错: {se}")
            print(">>> 安全保存完毕，程序安全退出。请在恢复网络连接后重新重启脚本。 <<<")
            sys.exit(1)
        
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
        
        prev_score = 0

        pause = False

        # 【重点】定义本局第一帧的绝对目标时间
        next_frame_time = time.time()
        
        static_frame_count = 0 # 记录画面连续静止的跳帧数

        no_op = np.random.randint(0, 15) # 0~9随机等待若干帧，增加初始状态的多样性        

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
                if no_op > 0:
                    action = 0 # 前几帧强制不动，增加初始状态的多样性
                    no_op -= 1
                if update_count == 1:
                    action = 1 # 第一帧强制跳跃，帮助小鸟离开起始管道，进入正常的游戏循环
                env.take_action(action)

                # 控制循环速度（高精度绝对时间控帧）
                next_frame_time += frame_interval
                sleep_time = next_frame_time - time.time()
                
                if sleep_time > 0:
                    # 混合睡眠：留 2ms 死等，其余时间出让 CPU
                    if sleep_time > 0.002:
                        time.sleep(sleep_time - 0.002)
                    while time.time() < next_frame_time:
                        pass
                else:
                    # 如果超时（例如反向传播耗时过长），重置基准时间，防止疯狂补帧加速
                    next_frame_time = time.time()
                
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
                
                # 3. 读取真正的内部过柱子分数，彻底消减时间漂移噪声
                current_score = env.get_score()
                
                # --- 奖励计算 ---
                if current_score > prev_score:
                    reward = 10.0 # 【核心】过大奖！真正指引网络的目标
                    prev_score = current_score
                    total_score_count += 1
                else:
                    reward = 0.0 # 存活微小奖励，作为早期的学习梯度
                
                # --- 判断死亡 ---
                # 直接通过后台 JS 返回的死亡状态 (底层引擎判定：当碰到管子/地面或者未开始的状态)
                if env.is_done():
                    done = True
                    reward = -10.0 # 致命惩罚！毫无延迟地惩罚在这个关键动作上！

                    final_score = current_score
                    print(f"游戏结束，最终分数: {final_score}")

                # 4. 存经验池
                replay_buffer.add(game_state, action, reward, next_game_state, done)
                
                # 5. 训练更新
                if replay_buffer.size() > config.MINIMAL_SIZE:
                    if step_count % 4 == 0: # 每4帧更新一次，保持高响应
                        b_gs, b_a, b_r, b_ngs, b_d, indices, weights = replay_buffer.sample(config.BATCH_SIZE)
                        transition_dict = {
                            'game_states': b_gs,
                            'actions': b_a,
                            'rewards': b_r,
                            'next_game_states': b_ngs,
                            'dones': b_d,
                            'weights': weights
                        }
                        loss, td_errors = agent.update(transition_dict)
                        
                        # 利用 TD-Error 更新经验池的优先级(核心改动)
                        replay_buffer.update_priorities(indices, td_errors)
                        
                        # 衰减 epsilon（加快衰减：200000次更新后降为最低）
                        agent.epsilon -= (config.INITIAL_EPSILON - config.FINAL_EPSILON) / 70000
                        agent.epsilon = max(config.FINAL_EPSILON, agent.epsilon)
                        total_loss += loss
                
                game_state = next_game_state
                game_screen_gray = next_game_screen_gray
                total_reward += reward
                if done:
                    # final_score = env.get_score()
                    print(f"[{i_episode}] 检测到游戏结束, [最终得分]: {final_score} | 结算总奖励: {total_reward:.2f}")
                    # 使用 agent.count (全局更新步数) 记录 TensorBoard，确保重启训练不重叠、不断层
                    if hasattr(agent, 'writer'):
                        agent.writer.add_scalar('Episode/Score', final_score, agent.count)
                        agent.writer.add_scalar('Episode/Total_Reward', total_reward, agent.count)


        avg_loss = total_loss / update_count if update_count > 0 else 0
        avg_reward = total_reward / update_count if update_count > 0 else 0
        episode_time = time.time() - episode_start_time
        fps = step_count / episode_time if episode_time > 0 else 0
        action_fps = action_frame_count / episode_time if episode_time > 0 else 0
        print(f"第 {i_episode} 轮结束 | 游戏得分: {final_score} | 平均奖励: {avg_reward:.7f} | 平均 Loss: {avg_loss:.5f} | Epsilon: {agent.epsilon:.8f}")
        print(f"| 总帧率: {fps:.2f} FPS | 动作帧率: {action_fps:.2f} FPS")
        print(f"| 经验池大小: {replay_buffer.size()} | 总过柱数: {total_score_count}")


        # 延长模型保存频率，大约每半小时(150 局) 一次
        if i_episode % 500 == 0 and i_episode > 0:
            agent.save_model()
        
        # 将庞大的经验池保存频率大幅延长（降低 SSD 损耗并告别 20 局卡死现象）
        if i_episode % 4000 == 0 and i_episode > 0:
            replay_buffer.save(buffer_save_path)
