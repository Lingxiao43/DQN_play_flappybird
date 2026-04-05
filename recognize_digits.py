import cv2
import numpy as np
from grabscreen import grab_screen
import config

# 标准化尺寸
STD_W, STD_H = 20, 30 

print("正在加载并格式化数字模板...")
templates = []
for i in range(10):
    t_img = cv2.imread(f'digit/digit_{i}.png', 0)
    if t_img is not None:
        # 模板也处理成白字黑底
        _, t_bin = cv2.threshold(t_img, 127, 255, cv2.THRESH_BINARY_INV) 
        t_bin = cv2.resize(t_bin, (STD_W, STD_H))
        templates.append(t_bin)

def get_num_lines(match_threshold=0.5):
    img = grab_screen(config.CLEAN_WINDOW)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 【注意】针对黑字绿底：120 阈值下，黑色数字应该变白，背景变黑
    _, binary = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

    # 显示完整的二值化结果，检查数字是否清晰可见
    # cv2.imshow("Debug_Full_Binary", binary)

    img_h, img_w = binary.shape
    num_digits = 6
    digit_step_w = img_w / num_digits 

    result_str = ""
    for i in range(num_digits):
        x_start = int(i * digit_step_w)
        x_end = int((i + 1) * digit_step_w)
        
        roi = binary[:, x_start:x_end]
        if roi.size == 0: continue
        
        # 缩放
        roi_resized = cv2.resize(roi, (STD_W, STD_H))
        
        # 【新增：调试显示】显示当前正在识别的这一位数字是什么样的
        # cv2.imshow(f"Digit_Slot_{i}", roi_resized)
        
        # 模板匹配
        scores = [cv2.matchTemplate(roi_resized, t, cv2.TM_CCOEFF_NORMED).max() for t in templates]
        max_score = max(scores)
        
        if max_score > match_threshold:
            digit = np.argmax(scores)
            result_str += str(digit)
            
    # 给窗口一点刷新时间，否则看不了窗口
    cv2.waitKey(1)
            
    if result_str == "": return 0
    try:
        return int(result_str)
    except:
        return 0