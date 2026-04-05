# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 10:37:50 2020

@author: pang
"""

"""
模拟键盘输入
"""

import ctypes
import time

SendInput = ctypes.windll.user32.SendInput


A = 0x1E
B = 0x30
C = 0x2E
D = 0x20
E = 0x12
F = 0x21
G = 0x22
H = 0x23
I = 0x17
J = 0x24
K = 0x25
L = 0x26
M = 0x32
N = 0x31
O = 0x18
P = 0x19
Q = 0x10
R = 0x13
S = 0x1F
T = 0x14
U = 0x16
V = 0x2F
W = 0x11
X = 0x2D
Y = 0x15
Z = 0x2C

NUM_1 = 0x02
NUM_2 = 0x03
NUM_3 = 0x04
NUM_4 = 0x05
NUM_5 = 0x06
NUM_6 = 0x07
NUM_7 = 0x08
NUM_8 = 0x09
NUM_9 = 0x0A
NUM_0 = 0x0B

ESC = 0x01
ENTER = 0x1C     # 回车 (Return)
SPACE = 0x39     # 空格
BACKSPACE = 0x0E # 退格键
TAB = 0x0F

LSHIFT = 0x2A    # 左 Shift
RSHIFT = 0x36    # 右 Shift
LCTRL = 0x1D     # 左 Ctrl
RCTRL = 0x9D     # 右 Ctrl
LALT = 0x38      # 左 Alt
RALT = 0xB8      # 右 Alt
CAPSLOCK = 0x3A  # 大写锁定
WIN = 0xDB       # Windows 键

UP = 0xC8        # 向上
DOWN = 0xD0      # 向下
LEFT = 0xCB      # 向左
RIGHT = 0xCD     # 向右

F1 = 0x3B
F2 = 0x3C
F3 = 0x3D
F4 = 0x3E
F5 = 0x3F
F6 = 0x40
F7 = 0x41
F8 = 0x42
F9 = 0x43
F10 = 0x44
F11 = 0x57
F12 = 0x58

# C struct redefinitions 
PUL = ctypes.POINTER(ctypes.c_ulong)
class KeyBdInput(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_ulong),
                ("wParamL", ctypes.c_short),
                ("wParamH", ctypes.c_ushort)]

class MouseInput(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time",ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class Input_I(ctypes.Union):
    _fields_ = [("ki", KeyBdInput),
                 ("mi", MouseInput),
                 ("hi", HardwareInput)]

class Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong),
                ("ii", Input_I)]

# Actuals Functions

def PressKey(hexKeyCode):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    ii_.ki = KeyBdInput( 0, hexKeyCode, 0x0008, 0, ctypes.pointer(extra) )
    x = Input( ctypes.c_ulong(1), ii_ )
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def ReleaseKey(hexKeyCode):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    ii_.ki = KeyBdInput( 0, hexKeyCode, 0x0008 | 0x0002, 0, ctypes.pointer(extra) )
    x = Input( ctypes.c_ulong(1), ii_ )
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def mouse_left_click():
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    # 鼠标左键按下
    ii_.mi = MouseInput(0, 0, 0, 0x0002, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(0), ii_)
    SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))
    # 鼠标左键抬起
    ii_.mi = MouseInput(0, 0, 0, 0x0004, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(0), ii_)
    SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def mouse_right_click():
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    # 鼠标右键按下
    ii_.mi = MouseInput(0, 0, 0, 0x0008, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(0), ii_)
    SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))
    # 鼠标右键抬起
    ii_.mi = MouseInput(0, 0, 0, 0x0010, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(0), ii_)
    SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

# 说明：x, y 需要是 0~65535 的绝对坐标（屏幕左上角为0,0，右下角为65535,65535），需要做归一化。
def mouse_move(x, y):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    # 0x0001 | 0x8000 表示绝对坐标
    ii_.mi = MouseInput(x, y, 0, 0x0001 | 0x8000, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(0), ii_)
    SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def mouse_wheel(delta):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    ii_.mi = MouseInput(0, 0, delta, 0x0800, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(0), ii_)
    SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))
    
t = 0.02
    
def press_up(): # 上转
    PressKey(UP)
    time.sleep(t)
    ReleaseKey(UP)

def press_down(): # 下转
    PressKey(DOWN)
    time.sleep(t)
    ReleaseKey(DOWN)

def press_left(): # 左转
    PressKey(LEFT)
    time.sleep(t)
    ReleaseKey(LEFT)
    
def press_right(): # 右转
    PressKey(RIGHT)
    time.sleep(t)
    ReleaseKey(RIGHT)

def press_space(): # 硬降
    PressKey(SPACE)
    time.sleep(t)
    ReleaseKey(SPACE)
    


if __name__ == '__main__':
    time.sleep(5)
    time1 = time.time()
    while(True):
        if abs(time.time()-time1) > 5:
            break
        else:
            PressKey(M)
            time.sleep(0.1)
            ReleaseKey(M)
            time.sleep(0.2)
        
    
    PressKey(W)
    time.sleep(0.4)
    ReleaseKey(W)
    time.sleep(1)
    
    PressKey(J)
    time.sleep(0.1)
    ReleaseKey(J)
    time.sleep(1)