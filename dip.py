import cv2
import numpy as np
import os

def get_hsv_color(h, s, v):
    if 20 <= h <= 35:
        return "yellow"
    
    if 35 < h <= 85:
        return "green"

    if 95 <= h <= 130:
        return "blue"

    if (h < 30 or h > 170) and v < 165 and s > 40:
        return "brown"

    if (h <= 12 or h >= 155) and v > 140 and s < 200:
        return "pink"
    
    return "unknown"

def process_black_ball(img_hsv, result_img):
    detected_balls = []
    
    mask_black = cv2.inRange(img_hsv, np.array([0, 0, 0]), np.array([180, 80, 110]))

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, kernel_close)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_OPEN, kernel_open)

    contours, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 800: continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0: continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        if circularity > 0.65:
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            center = (int(x), int(y))
            radius = int(radius)
            
            detected_balls.append(('black', center))
            
            cv2.circle(result_img, center, radius, (0, 255, 0), 2)
            cv2.circle(result_img, center, 3, (0, 0, 255), -1)
            cv2.putText(result_img, "black", (center[0]-30, center[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return detected_balls

def process_color_balls(img_hsv, result_img):
    detected_balls = []
    h_ch, s_ch, v_ch = cv2.split(img_hsv)
    
    _, mask_color = cv2.threshold(s_ch, 45, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_color = cv2.morphologyEx(mask_color, cv2.MORPH_OPEN, kernel)
    mask_color = cv2.morphologyEx(mask_color, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1000: continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)
        center = (int(x), int(y))
        radius = int(radius)

        if radius < 15: continue
       
        mask_roi = np.zeros(h_ch.shape, dtype=np.uint8)
        
        cv2.circle(mask_roi, center, int(radius * 0.6), 255, -1)
        mean_val = cv2.mean(img_hsv, mask=mask_roi)
        
        color_name = get_hsv_color(mean_val[0], mean_val[1], mean_val[2])

        if color_name != "unknown":
            detected_balls.append((color_name, center))
            
            # 绘制
            cv2.circle(result_img, center, radius, (0, 255, 0), 2)
            cv2.circle(result_img, center, 3, (0, 0, 255), -1)
            cv2.putText(result_img, color_name, (center[0]-30, center[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return detected_balls

def main():
    input_folder = "test"
    output_folder = "result"
    os.makedirs(output_folder, exist_ok=True)

    if not os.path.exists(input_folder):
        print(f"Error: 文件夹 '{input_folder}' 不存在")
        return

    # 定义颜色编号映射
    color_map = {
        "black": 0,
        "pink": 1,
        "blue": 2,
        "brown": 3,
        "green": 4,
        "yellow": 5
    }

    print(f"开始处理文件夹 '{input_folder}' 下的图片...\n")

    for filename in os.listdir(input_folder):
        if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)
        if img is None: continue

        result_img = img.copy()
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 当前图片的球体列表
        current_img_balls = []
        
        # 1. 识别彩色球
        current_img_balls.extend(process_color_balls(hsv, result_img))
        
        # 2. 识别黑球
        current_img_balls.extend(process_black_ball(hsv, result_img))

        # 3. 格式化当前图片的数据：[[x, y, 编号], ...]
        current_img_data = []
        for color_str, center in current_img_balls:
            if color_str in color_map:
                x, y = center
                code = color_map[color_str]
                current_img_data.append([x, y, code])

        # 4. 转换为 numpy 二维数组
        final_output = np.array(current_img_data)
        
        # 5. 保存结果图
        save_path = os.path.join(output_folder, "result_" + filename)
        cv2.imwrite(save_path, result_img)
        
        # 6. 单独打印当前图片的数组结果
        print(f"图片: {filename}")
        print("作业输出 (np二维数组):")
        # 如果数组为空（没识别到球），打印空数组 []
        if len(final_output) == 0:
             print("[]") # 或者 print(np.array([]))
        else:
             print(final_output)
        print("-" * 30)

    print(" 全部处理完成")

if __name__ == "__main__":
    main()