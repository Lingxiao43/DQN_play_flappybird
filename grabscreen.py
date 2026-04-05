# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 12:14:29 2020

@author: pang
"""

"""
获取屏幕图像
"""

import cv2
import numpy as np
import win32gui, win32ui, win32con, win32api
import ctypes

# 新增：让程序感知 DPI 缩放，避免坐标错位
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)  # Win10/11
except:
    ctypes.windll.user32.SetProcessDPIAware()  # Win7 兼容

def grab_screen(region=None, hwnd=None):
    """
    参数:
        region: 截图区域 (left, top, right, bottom)，为 None 时抓整个窗口/桌面
        hwnd: 窗口句柄，为 None 时抓桌面
    """

    if hwnd is None:
        hwin = win32gui.GetDesktopWindow()
    else:
        hwin = hwnd  # 抓指定窗口

    if region:
            left,top,x2,y2 = region
            width = x2 - left + 1
            height = y2 - top + 1
    else:
        if hwnd is None:
            # 抓整个桌面
            width = win32api.GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN)
            height = win32api.GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN)
            left = win32api.GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
            top = win32api.GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)
        else:
            # 抓整个指定窗口
            left, top, x2, y2 = win32gui.GetWindowRect(hwin)
            width = x2 - left
            height = y2 - top
 
    if width <= 0 or height <= 0:
        print(f"grab_screen: left={left}, top={top}, width={width}, height={height}")
        raise ValueError(f"Invalid grab_screen region: width={width}, height={height}, region={region}")

    hwindc = win32gui.GetWindowDC(hwin)
    srcdc = win32ui.CreateDCFromHandle(hwindc)
    memdc = srcdc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(srcdc, width, height)
    memdc.SelectObject(bmp)
    memdc.BitBlt((0, 0), (width, height), srcdc, (left, top), win32con.SRCCOPY)
    
    signedIntsArray = bmp.GetBitmapBits(True)
    img = np.fromstring(signedIntsArray, dtype='uint8')
    img.shape = (height,width,4)

    srcdc.DeleteDC()
    memdc.DeleteDC()
    win32gui.ReleaseDC(hwin, hwindc)
    win32gui.DeleteObject(bmp.GetHandle())

    return img