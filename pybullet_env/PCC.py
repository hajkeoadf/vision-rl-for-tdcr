import numpy as np
import math

def rotationMatrix(a, b):
    """
    根据弯曲角度a和弯曲方向b计算旋转矩阵
    
    参数:
    a: 弯曲角度 (弧度)
    b: 弯曲方向 (弧度)
    
    返回:
    R: 3x3旋转矩阵
    """
    # 绕z轴旋转b，然后绕y轴旋转a
    Rz = np.array([
        [np.cos(b), -np.sin(b), 0],
        [np.sin(b), np.cos(b), 0],
        [0, 0, 1]
    ])
    
    Ry = np.array([
        [np.cos(a), 0, np.sin(a)],
        [0, 1, 0],
        [-np.sin(a), 0, np.cos(a)]
    ])
    
    return Rz @ Ry

def f_PCC_ab(a, b):
    """
    输入: a [a1, a2, a3] 弯曲角（弧度）
          b [b1, b2, b3] 偏转角（弧度）
    输出: y [p1x,p1y,p1z, p2x,...] ∈ R^{9n}
          - 输出所有磁盘点的3D坐标，共3n个点（每段n个点），每个点3维坐标
    """
    # ====== 常量定义 ======
    d = 12              # 圆盘间间距
    n = 10             # 每段的磁盘数量
    
    # 初始化输出数组（3 * 3n行，1列）
    y = np.zeros(3 * 3 * n)
    
    # 计算每段的曲率
    L_seg = n * d  # 每段固定长度
    k = a / L_seg  # 曲率
    
    # ====== 第1段 ======
    # 遍历段1内的n个磁盘点
    for disk in range(1, n + 1):
        idx = 3 * (disk - 1)  # 索引（Python从0开始）
        s = d * disk  # 弧长
        
        if abs(k[0]) < 1e-6:
            y[idx] = 0
            y[idx + 1] = 0
            y[idx + 2] = s
        else:
            y[idx] = (1 / k[0]) * (1 - np.cos(k[0] * s)) * np.cos(b[0])
            y[idx + 1] = (1 / k[0]) * (1 - np.cos(k[0] * s)) * np.sin(b[0])
            y[idx + 2] = (1 / k[0]) * np.sin(k[0] * s)
    
    # ====== 第2段 ======
    # 遍历段2内的n个磁盘点
    for disk in range(1, n + 1):
        idx = 3 * n + 3 * (disk - 1)  # 索引
        s = d * disk  # 弧长
        
        if abs(k[1]) < 1e-6:
            local_2 = np.array([0, 0, s])
        else:
            local_2 = np.array([
                (1 / k[1]) * (1 - np.cos(k[1] * s)) * np.cos(b[1]),
                (1 / k[1]) * (1 - np.cos(k[1] * s)) * np.sin(b[1]),
                (1 / k[1]) * np.sin(k[1] * s)
            ])
        
        # 旋转和平移变换
        inc_2 = rotationMatrix(a[0], b[0]) @ local_2
        y[idx] = y[3 * n - 3] + inc_2[0]  # 修正索引
        y[idx + 1] = y[3 * n - 2] + inc_2[1]
        y[idx + 2] = y[3 * n - 1] + inc_2[2]
    
    # ====== 第3段 ======
    # 遍历段3内的n个磁盘点
    for disk in range(1, n + 1):
        idx = 6 * n + 3 * (disk - 1)  # 索引
        s = d * disk  # 弧长
        
        if abs(k[2]) < 1e-6:
            local_3 = np.array([0, 0, s])
        else:
            local_3 = np.array([
                (1 / k[2]) * (1 - np.cos(k[2] * s)) * np.cos(b[2]),
                (1 / k[2]) * (1 - np.cos(k[2] * s)) * np.sin(b[2]),
                (1 / k[2]) * np.sin(k[2] * s)
            ])
        
        # 旋转和平移变换
        R_total = rotationMatrix(a[0], b[0]) @ rotationMatrix(a[1], b[1])
        inc_3 = R_total @ local_3
        y[idx] = y[6 * n - 3] + inc_3[0]  # 修正索引
        y[idx + 1] = y[6 * n - 2] + inc_3[1]
        y[idx + 2] = y[6 * n - 1] + inc_3[2]
    
    return y


def f_PCC(x):
    """
    PCC模型正运动学计算函数
    
    输入: x [q11, q12, q13, q21, q22, q23, q31, q32, q33] 
      - 每段只保留3个驱动绳长度变量
      - 总维度：3段 × 3驱动绳 = 9维
    
    输出: 
      y: 所有磁盘点的3D坐标，共3n个点（每段n个点），每个点3维坐标
      a: 各段的弯曲角度 (3x1)
      b: 各段的弯曲方向 (3x1)
      k: 各段的曲率 (3x1)
    """
    
    # ====== 常量定义 ======
    r = 7.2  # 驱动绳到中心轴的径向距离（单位：毫米）
    d = 12  # 圆盘间间距
    n = 10  # 每段的磁盘数量
    L_seg = n * d  # 每段固定长度（不可伸缩）
    k_threshold = 1e-6  # 曲率阈值
    
    # 初始化输出数组（3 * 3n行，1列）
    y = np.zeros(3 * 3 * n)
    
    # ====== 第一段计算 ======
    # 提取第一段的3个驱动绳长度
    l1, l2, l3 = x[0], x[1], x[2]
    
    # 计算驱动绳长度差
    delta_L1 = np.array([
        l1 - np.mean([l1, l2, l3]),
        l2 - np.mean([l1, l2, l3]),
        l3 - np.mean([l1, l2, l3])
    ])
    
    # 计算曲率k1
    delta_sq = delta_L1[0]**2 + delta_L1[1]**2 + delta_L1[2]**2 \
               - delta_L1[0]*delta_L1[1] - delta_L1[0]*delta_L1[2] - delta_L1[1]*delta_L1[2]
    k1 = 2/(3*r*L_seg) * np.sqrt(max(delta_sq, k_threshold))
    
    # 计算弯曲角度a1
    a1 = k1 * L_seg
    
    # 计算弯曲半径R1
    R1 = 1 / k1 if k1 != 0 else float('inf')
    
    # 计算弯曲方向b1
    diff1_1 = delta_L1[0] - delta_L1[1]
    diff1_2 = delta_L1[0] - delta_L1[2]
    is_straight_1 = abs(diff1_1) < k_threshold and abs(diff1_2) < k_threshold
    
    if is_straight_1:
        b1 = 0
    else:
        b1 = math.atan2(math.sqrt(3)*(delta_L1[2]-delta_L1[1]), 
                       delta_L1[1] + delta_L1[2] - 2*delta_L1[0])
    
    # ====== 遍历段1内的n个磁盘点 ======
    for disk in range(1, n+1):
        # 计算当前磁盘点在输出数组y中的索引
        idx = 3 * (disk - 1)
        
        # 计算当前点到段根部的弧长
        s = d * disk
        
        if is_straight_1:
            y[idx] = 0
            y[idx+1] = 0
            y[idx+2] = s
        else:
            # 常曲率模型（标准PCC公式）
            y[idx] = (1/k1)*(1 - np.cos(k1*s)) * np.cos(b1)  # X坐标
            y[idx+1] = (1/k1)*(1 - np.cos(k1*s)) * np.sin(b1)  # Y坐标
            y[idx+2] = (1/k1)*np.sin(k1*s)  # Z坐标
    
    # ====== 计算第一段三根驱动绳的偏转角度 ======
    m4_1 = math.pi/3 - b1
    m5_1 = math.pi - b1
    m6_1 = 5*math.pi/3 - b1
    
    # 线_段
    r4_1 = R1 - r * np.cos(m4_1)
    r5_1 = R1 - r * np.cos(m5_1)
    r6_1 = R1 - r * np.cos(m6_1)
    
    # 解耦，计算线4、5、6在第二段的长度
    l4 = x[3] - (n * np.sqrt(2 * r4_1**2 * (1 - np.cos(k1 * d))))
    l5 = x[4] - (n * np.sqrt(2 * r5_1**2 * (1 - np.cos(k1 * d))))
    l6 = x[5] - (n * np.sqrt(2 * r6_1**2 * (1 - np.cos(k1 * d))))
    
    # ====== 第二段计算 ======
    delta_L2 = np.array([
        l4 - np.mean([l4, l5, l6]),
        l5 - np.mean([l4, l5, l6]),
        l6 - np.mean([l4, l5, l6])
    ])
    
    # 计算曲率k2
    delta_sq2 = delta_L2[0]**2 + delta_L2[1]**2 + delta_L2[2]**2 \
                - delta_L2[0]*delta_L2[1] - delta_L2[0]*delta_L2[2] - delta_L2[1]*delta_L2[2]
    k2 = (2/(3*r*L_seg)) * np.sqrt(max(delta_sq2, k_threshold))
    
    # 计算弯曲角度a2
    a2 = k2 * L_seg
    
    # 计算弯曲半径R2
    R2 = 1 / k2 if k2 != 0 else float('inf')
    
    # 计算弯曲方向b2
    diff2_1 = delta_L2[0] - delta_L2[1]
    diff2_2 = delta_L2[0] - delta_L2[2]
    is_straight_2 = abs(diff2_1) < k_threshold and abs(diff2_2) < k_threshold
    
    if is_straight_2:
        b2 = 0
    else:
        b2 = math.pi/3 + math.atan2(math.sqrt(3)*(delta_L2[2]-delta_L2[1]), 
                                   delta_L2[1] + delta_L2[2] - 2*delta_L2[0])
    
    # ====== 遍历段2内的n个磁盘点 ======
    for disk in range(1, n+1):
        # 计算当前磁盘点在输出数组y中的索引
        idx = 3*n + 3*(disk-1)
        
        # 计算当前点到段根部的弧长
        s = d * disk
        
        if is_straight_2:
            local_2 = np.array([0, 0, s])
        else:
            # 常曲率模型（标准PCC公式）
            local_2 = np.array([
                (1/k2)*(1 - np.cos(k2*s)) * np.cos(b2),
                (1/k2)*(1 - np.cos(k2*s)) * np.sin(b2),
                (1/k2)*np.sin(k2*s)
            ])
        
        # 应用旋转矩阵
        inc_2 = rotationMatrix(a1, b1) @ local_2
        inc_x, inc_y, inc_z = inc_2
        
        # 加上第一段末端点的坐标
        y[idx] = y[3*n-3] + inc_x
        y[idx+1] = y[3*n-2] + inc_y
        y[idx+2] = y[3*n-1] + inc_z
    
    # ====== 计算第一、二段相关驱动绳的偏转角度 ======
    m7_1 = math.pi/6 - b1
    m8_1 = 5*math.pi/6 - b1
    m9_1 = 9*math.pi/6 - b1
    
    m7_2 = math.pi/6 - b2
    m8_2 = 5*math.pi/6 - b2
    m9_2 = 9*math.pi/6 - b2
    
    # 线_段
    r7_1 = R1 - r * np.cos(m7_1)
    r8_1 = R1 - r * np.cos(m8_1)
    r9_1 = R1 - r * np.cos(m9_1)
    
    r7_2 = R2 - r * np.cos(m7_2)
    r8_2 = R2 - r * np.cos(m8_2)
    r9_2 = R2 - r * np.cos(m9_2)
    
    # 解耦，计算线7、8、9在第三段的长度
    l7 = x[6] - (n * np.sqrt(2 * r7_1**2 * (1 - np.cos(k1 * d)))) \
                 - (n * np.sqrt(2 * r7_2**2 * (1 - np.cos(k2 * d))))
    
    l8 = x[7] - (n * np.sqrt(2 * r8_1**2 * (1 - np.cos(k1 * d)))) \
                 - (n * np.sqrt(2 * r8_2**2 * (1 - np.cos(k2 * d))))
    
    l9 = x[8] - (n * np.sqrt(2 * r9_1**2 * (1 - np.cos(k1 * d)))) \
                 - (n * np.sqrt(2 * r9_2**2 * (1 - np.cos(k2 * d))))
    
    # ====== 第三段计算 ======
    delta_L3 = np.array([
        l7 - np.mean([l7, l8, l9]),
        l8 - np.mean([l7, l8, l9]),
        l9 - np.mean([l7, l8, l9])
    ])
    
    # 计算曲率k3
    delta_sq3 = delta_L3[0]**2 + delta_L3[1]**2 + delta_L3[2]**2 \
                - delta_L3[0]*delta_L3[1] - delta_L3[0]*delta_L3[2] - delta_L3[1]*delta_L3[2]
    k3 = (2/(3*r*L_seg)) * np.sqrt(max(delta_sq3, k_threshold))
    
    # 计算弯曲角度a3
    a3 = k3 * L_seg
    
    # 计算弯曲半径R3
    R3 = 1 / k3 if k3 != 0 else float('inf')
    
    # 计算弯曲方向b3
    diff3_1 = delta_L3[0] - delta_L3[1]
    diff3_2 = delta_L3[0] - delta_L3[2]
    is_straight_3 = abs(diff3_1) < k_threshold and abs(diff3_2) < k_threshold
    
    if is_straight_3:
        b3 = 0
    else:
        b3 = math.pi/6 + math.atan2(math.sqrt(3)*(delta_L3[2]-delta_L3[1]), 
                                   delta_L3[1] + delta_L3[2] - 2*delta_L3[0])
    
    # ====== 遍历段3内的n个磁盘点 ======
    for disk in range(1, n+1):
        # 计算当前磁盘点在输出数组y中的索引
        idx = 6*n + 3*(disk-1)
        
        # 计算当前点到段根部的弧长
        s = d * disk
        
        if is_straight_3:
            local_3 = np.array([0, 0, s])
        else:
            # 常曲率模型（标准PCC公式）
            local_3 = np.array([
                (1/k3)*(1 - np.cos(k3*s)) * np.cos(b3),
                (1/k3)*(1 - np.cos(k3*s)) * np.sin(b3),
                (1/k3)*np.sin(k3*s)
            ])
        
        # 应用旋转矩阵（第一段和第二段的旋转矩阵相乘）
        R_total = rotationMatrix(a1, b1) @ rotationMatrix(a2, b2)
        inc_3 = R_total @ local_3
        inc_x, inc_y, inc_z = inc_3
        
        # 加上第二段末端点的坐标
        y[idx] = y[6*n-3] + inc_x
        y[idx+1] = y[6*n-2] + inc_y
        y[idx+2] = y[6*n-1] + inc_z
    
    # 返回结果
    a = np.array([a1, a2, a3])
    b = np.array([b1, b2, b3])
    k = np.array([k1, k2, k3])
    
    return y, a, b, k

# 示例使用
if __name__ == "__main__":
    # 创建一个示例输入向量（9个驱动绳长度）
    x_example = np.array([85, 85, 85, 85, 85, 85, 85, 85, 85])
    
    # 计算PCC模型
    y, a, b, k = f_PCC(x_example)
    
    print(f"输出y的形状: {y.shape}")
    print(f"弯曲角度a: {a}")
    print(f"弯曲方向b: {b}")
    print(f"曲率k: {k}")
    
    # 可以进一步将y转换为点云格式
    points = y.reshape(-1, 3)  # 转换为(n*3) x 3的数组
    print(f"前5个点的坐标:")
    for i in range(min(5, len(points))):
        print(f"  点{i+1}: {points[i]}")