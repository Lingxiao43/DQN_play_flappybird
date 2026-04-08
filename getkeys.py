# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 12:03:44 2020

@author: pang
"""

"""
读取键盘输入
"""

'''
这是因为 win32api.GetAsyncKeyState() 函数在底层需要接收的是 Windows 的虚拟键码 (Virtual-Key Code)，而不是字符的 ASCII 码。

对于字母（A-Z）和数字（0-9），它们的 ASCII 码刚好与虚拟键码的值相等（所以 ord('A') 或者 ord('5') 是能生效的）。
但是，标点符号的 ASCII 码和虚拟键码并不相等！

比如：

ord('.') 的值是 46。但在 Windows 虚拟键码中，46 代表的是 Delete 键。所以当你按 . 的时候，系统检测不到 46。真正的 . 键的虚拟键码是 190 (0xBE)。
, 的真正的虚拟键码是 188 (0xBC)。
/ 的真正的虚拟键码是 191 (0xBF)。
\ 的真正的虚拟键码是 220 (0xDC)。
'''

# 建立一个特殊字符到虚拟键码的映射表
special_keys = {
    ',': 188,
    '.': 190,
    '/': 191,
    '\\': 220,
    ' ': 32 # 空格键
}

import win32api as wapi
import time

keyList = ["\b"]
for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
    keyList.append(char)

def key_check():
    keys = []
    for key in keyList:
        if wapi.GetAsyncKeyState(ord(key)):
            keys.append(key)
    # 检查特殊符号
    for key, vk_code in special_keys.items():
        if wapi.GetAsyncKeyState(vk_code):
            keys.append(key)
    return keys
