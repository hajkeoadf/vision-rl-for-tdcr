"""
PCC 模型：从弯曲角 a 和偏转角 b 计算所有磁盘点的 3D 坐标
与 MATLAB 版本 f_PCC_ab.m 对应
"""
import numpy as np


def rotation_matrix(a, b):
    """
    旋转矩阵（与 MATLAB rotationMatrix.m 一致）
    输入: a, b 弧度
    输出: R 3x3
    """
    ca = np.cos(a)
    sa = np.sin(a)
    cb = np.cos(b)
    sb = np.sin(b)
    R = np.array([
        [cb * ca, -sb, cb * sa],
        [sb * ca,  cb, sb * sa],
        [-sa,       0, ca     ]
    ])
    return R


def f_PCC_ab(a, b, n=10, d=12):
    """
    从弯曲角 a 和偏转角 b 计算所有磁盘点的 3D 坐标。

    输入:
        a: [a1, a2] 弯曲角（弧度），可为 list/array，长度 2
        b: [b1, b2] 偏转角（弧度），可为 list/array，长度 2
        n: 每段磁盘数量，默认 10
        d: 圆盘间距 (mm)，默认 12

    输出:
        y: 一维数组，长度 3*2*n，顺序为
           [p1x, p1y, p1z, p2x, p2y, p2z, ...]
           共 2n 个点（第 1 段 n 个点 + 第 2 段 n 个点）
    """
    a = np.atleast_1d(a).astype(float)
    b = np.atleast_1d(b).astype(float)
    if a.size != 2 or b.size != 2:
        raise ValueError('a 和 b 必须为长度 2 的数组')

    # 每段长度与曲率
    L_seg = n * d
    k = a / L_seg

    # 输出：3 * 2n 个标量
    y = np.zeros(3 * 2 * n)

    # ====== 第 1 段 ======
    for disk in range(1, n + 1):
        idx = 3 * (disk - 1)   # 起始索引（0-based）
        s = d * disk           # 弧长

        if abs(k[0]) < 1e-6:
            y[idx]     = 0
            y[idx + 1] = 0
            y[idx + 2] = s
        else:
            y[idx]     = (1 / k[0]) * (1 - np.cos(k[0] * s)) * np.cos(b[0])
            y[idx + 1] = (1 / k[0]) * (1 - np.cos(k[0] * s)) * np.sin(b[0])
            y[idx + 2] = (1 / k[0]) * np.sin(k[0] * s)

    # ====== 第 2 段 ======
    # 第 1 段最后一个点的坐标（作为第 2 段基准）
    base_idx = 3 * n - 3  # 0-based: 最后一个点的 x 的索引

    for disk in range(1, n + 1):
        idx = 3 * n + 3 * (disk - 1)
        s = d * disk

        if abs(k[1]) < 1e-6:
            local_2 = np.array([0.0, 0.0, s])
        else:
            local_2 = np.array([
                (1 / k[1]) * (1 - np.cos(k[1] * s)) * np.cos(b[1]),
                (1 / k[1]) * (1 - np.cos(k[1] * s)) * np.sin(b[1]),
                (1 / k[1]) * np.sin(k[1] * s)
            ])

        # 用第 1 段的旋转矩阵变换到世界系，并平移到第 1 段末端
        R1 = rotation_matrix(a[0], b[0])
        inc_2 = R1 @ local_2

        y[idx]     = y[base_idx]     + inc_2[0]
        y[idx + 1] = y[base_idx + 1] + inc_2[1]
        y[idx + 2] = y[base_idx + 2] + inc_2[2]

    return y


def f_PCC_ab_points(a, b, n=10, d=12):
    """
    与 f_PCC_ab 相同计算，但返回形状为 (2*n, 3) 的点坐标矩阵。
    每行为一个点的 [x, y, z]。
    """
    y = f_PCC_ab(a, b, n=n, d=d)
    return y.reshape(-1, 3)


if __name__ == '__main__':
    # 简单测试：与直臂相近的 a, b
    a = np.array([0.1, 0.1])
    b = np.array([0.0, 0.0])
    y = f_PCC_ab(a, b)
    pts = f_PCC_ab_points(a, b)
    print('f_PCC_ab 输出长度:', len(y))
    print('末端点 (最后一点):', pts[-1])
