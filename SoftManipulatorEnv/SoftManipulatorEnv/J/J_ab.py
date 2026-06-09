"""
两段柔性机械臂轨迹规划 - Python 版
对应 MATLAB J_ab.m，运动学使用 f_PCC_ab.py
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# 运动学：使用 f_PCC_ab
from f_PCC_ab import f_PCC_ab


# ========== 绳长模型（与 f_L1L2L3.m 一致）==========
def f_L1L2L3(a, b, n=10, d=12, h=4, r=7.2):
    """
    从弯曲角 a、b 计算 6 根驱动绳长度 (mm)。
    输入: a [a1, a2], b [b1, b2] 弧度
    输出: l (6,), delta_l (6,)
    """
    a = np.atleast_1d(a).astype(float)
    b = np.atleast_1d(b).astype(float)
    L1 = n * d
    L2 = n * d
    a1, a2 = a[0], a[1]
    b1, b2 = b[0], b[1]

    m1_1 = -b1
    m2_1 = 2/3*np.pi - b1
    m3_1 = 4/3*np.pi - b1
    m4_1 = 1/3*np.pi - b1
    m5_1 = np.pi - b1
    m6_1 = 5/3*np.pi - b1
    m4_2 = 1/3*np.pi - b2
    m5_2 = np.pi - b2
    m6_2 = 5/3*np.pi - b2

    R1 = L1 / a1
    R2 = L2 / a2
    r1_1 = R1 - r * np.cos(m1_1)
    r2_1 = R1 - r * np.cos(m2_1)
    r3_1 = R1 - r * np.cos(m3_1)
    r4_1 = R1 - r * np.cos(m4_1)
    r5_1 = R1 - r * np.cos(m5_1)
    r6_1 = R1 - r * np.cos(m6_1)
    r4_2 = R2 - r * np.cos(m4_2)
    r5_2 = R2 - r * np.cos(m5_2)
    r6_2 = R2 - r * np.cos(m6_2)

    def seg1(ri):
        return n * (np.sqrt(2 * ri**2 * (1 - np.cos(a1/n))) - 2*(h/2)*np.cos(a1/(10*2)) + h)

    def seg2(ri, aj):
        return n * (np.sqrt(2 * ri**2 * (1 - np.cos(aj/n))) - 2*(h/2)*np.cos(aj/(10*2)) + h)

    l1 = seg1(r1_1)
    l2 = seg1(r2_1)
    l3 = seg1(r3_1)
    l4 = seg1(r4_1) + seg2(r4_2, a2)
    l5 = seg1(r5_1) + seg2(r5_2, a2)
    l6 = seg1(r6_1) + seg2(r6_2, a2)

    l = np.array([l1, l2, l3, l4, l5, l6])
    delta_l = l - np.array([120, 120, 120, 240, 240, 240])
    return l, delta_l


# ========== 逆运动学 ==========
def numerical_jacobian(a, b):
    """数值雅可比：末端位置对 [a1, a2, b1, b2] 的偏导，3x4"""
    epsilon = 1e-6
    J = np.zeros((3, 4))
    y_base = f_PCC_ab(a, b)
    end_base = np.array(y_base[-3:])

    for i in range(2):
        a_pert = a.copy()
        a_pert[i] += epsilon
        y_pert = f_PCC_ab(a_pert, b)
        end_pert = np.array(y_pert[-3:])
        J[:, i] = (end_pert - end_base) / epsilon

    for i in range(2):
        b_pert = b.copy()
        b_pert[i] += epsilon
        y_pert = f_PCC_ab(a, b_pert)
        end_pert = np.array(y_pert[-3:])
        J[:, i+2] = (end_pert - end_base) / epsilon

    return J


def inverse_kinematics_pcc(target_point, a_current, b_current,
                           learning_rate=0.1, max_iterations=100, tolerance=1e-1):
    """
    逆运动学：求 a, b 使末端位置接近 target_point。
    使用雅可比伪逆更新，带约束。
    """
    target_point = np.atleast_1d(target_point).astype(float)
    if target_point.size != 3:
        raise ValueError('target_point 须为长度 3')
    target_point = target_point.ravel()

    a = np.array(a_current, dtype=float)
    b = np.array(b_current, dtype=float)

    for _ in range(max_iterations):
        y = f_PCC_ab(a, b)
        current_end = np.array(y[-3:])
        err = target_point - current_end
        err_norm = np.linalg.norm(err)

        if err_norm < tolerance:
            break

        J = numerical_jacobian(a, b)
        # J @ delta_theta ≈ err => delta_theta = pinv(J) @ err
        delta_theta = np.linalg.pinv(J) @ err
        delta_a = delta_theta[:2]
        delta_b = delta_theta[2:4]

        a = a + learning_rate * delta_a
        b = b + learning_rate * delta_b

        a = np.clip(a, -np.pi/2, np.pi/2)
        b = np.mod(b + np.pi, 2*np.pi) - np.pi

    return a, b


# ========== 绘图 ==========
def plot_arm_animation(ax, all_points, target):
    """在 ax 上绘制多帧机械臂形态与目标点"""
    n_frames = min(24, len(all_points))
    indices = np.linspace(0, len(all_points)-1, n_frames).astype(int)
    colors = plt.cm.tab20(np.linspace(0, 1, n_frames))

    for i, idx in enumerate(indices):
        pts = all_points[idx]
        x = pts[0::3]
        y = pts[1::3]
        z = pts[2::3]
        ax.plot(x, y, z, '-o', color=colors[i], linewidth=1.5, markersize=3,
                label=f'frame {idx+1}')

    ax.scatter(target[0], target[1], target[2], c='yellow', s=120, marker='s',
               edgecolors='k', label='target point', zorder=10)
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_box_aspect([1,1,1])


def plot_results(a_trajectory, b_trajectory, l_trajectory, delta_l_trajectory,
                 end_effector_positions, all_points_history, target_point, dt):
    """绘制轨迹、误差、角度与绳长"""
    time_steps = len(a_trajectory)
    t_vec = np.arange(time_steps) * dt
    target_point = np.asarray(target_point).ravel()

    fig = plt.figure(figsize=(14, 8))

    # 1) 末端轨迹
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ee = end_effector_positions
    ax1.plot(ee[:, 0], ee[:, 1], ee[:, 2], 'b-', linewidth=2, label='trajectory')
    ax1.scatter(target_point[0], target_point[1], target_point[2],
                c='r', s=80, marker='o', label='target point')
    ax1.scatter(ee[0, 0], ee[0, 1], ee[0, 2],
                c='g', s=60, marker='o', label='start point')
    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.legend(loc='best')
    ax1.set_box_aspect([1,1,1])

    # 2) 关键帧
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    plot_arm_animation(ax2, all_points_history, target_point)

    # 3) 位置误差
    ax3 = fig.add_subplot(2, 3, 3)
    err = np.linalg.norm(ee - target_point, axis=1)
    ax3.plot(t_vec, err, 'k-', linewidth=2)
    ax3.set_xlabel('time (s)')
    ax3.set_ylabel('position error (mm)')
    ax3.set_title('end position error')
    ax3.grid(True)

    # 4) 弯曲角
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(t_vec, a_trajectory[:, 0], 'r-', linewidth=2, label='a1')
    ax4.plot(t_vec, a_trajectory[:, 1], 'g-', linewidth=2, label='a2')
    ax4.set_xlabel('time (s)')
    ax4.set_ylabel('bending angle (rad)')
    ax4.set_title('bending angle change')
    ax4.legend(loc='best')
    ax4.grid(True)

    # 5) 偏转角
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(t_vec, b_trajectory[:, 0], 'r-', linewidth=2, label='b1')
    ax5.plot(t_vec, b_trajectory[:, 1], 'g-', linewidth=2, label='b2')
    ax5.set_xlabel('time (s)')
    ax5.set_ylabel('deflection angle (rad)')
    ax5.set_title('deflection angle change')
    ax5.legend(loc='best')
    ax5.grid(True)

    # 6) 绳长
    ax6 = fig.add_subplot(2, 3, 6)
    for j in range(6):
        ax6.plot(t_vec, l_trajectory[:, j], linewidth=2, label=f'l{j+1}')
    ax6.set_xlabel('time (s)')
    ax6.set_ylabel('cable length (mm)')
    ax6.set_title('cable length change')
    ax6.legend(loc='best', ncol=2)
    ax6.grid(True)

    plt.tight_layout()

    # 第二张图：绳长变化量
    fig2, ax = plt.subplots(1, 1, figsize=(10, 5))
    for j in range(6):
        ax.plot(t_vec, delta_l_trajectory[:, j], linewidth=2, label=f'l{j+1}')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('cable length change (mm)')
    ax.set_title('cable length change relative to initial cable length')
    ax.legend(loc='best', ncol=2)
    ax.grid(True)
    plt.tight_layout()

    plt.show()


# ========== 主程序 ==========
def run(target_point=None, a_initial=None, b_initial=None,
        total_time=5.0, dt=0.05, save_excel=True, plot=True):
    """
    运行轨迹规划：从初始 a,b 平滑运动到目标点对应的 a,b。

    参数:
        target_point: [x, y, z] 目标末端位置 (mm)
        a_initial, b_initial: 初始弯曲角、偏转角 (rad)
        total_time: 总时间 (s)
        dt: 时间步长 (s)
        save_excel: 是否保存 a/b/l/delta_l 到 xlsx
        plot: 是否绘图
    返回:
        dict 包含 a_trajectory, b_trajectory, l_trajectory, delta_l_trajectory,
        end_effector_positions, all_points_history
    """
    if target_point is None:
        target_point = np.array([-40.0, -40.0, 230.0])
    else:
        target_point = np.asarray(target_point).ravel()

    if a_initial is None:
        a_initial = np.array([0.1, 0.1])
    else:
        a_initial = np.asarray(a_initial).ravel()
    if b_initial is None:
        b_initial = np.array([0.0, 0.0])
    else:
        b_initial = np.asarray(b_initial).ravel()

    time_steps = int(round(total_time / dt))
    a_trajectory = np.zeros((time_steps, 2))
    b_trajectory = np.zeros((time_steps, 2))
    l_trajectory = np.zeros((time_steps, 6))
    delta_l_trajectory = np.zeros((time_steps, 6))
    end_effector_positions = np.zeros((time_steps, 3))
    all_points_history = [None] * time_steps

    a_current = a_initial.copy()
    b_current = b_initial.copy()

    print('开始轨迹规划 (Python)...')
    for step in range(time_steps):
        t_ratio = (step + 1) / time_steps
        smooth_t = 10*t_ratio**3 - 15*t_ratio**4 + 6*t_ratio**5

        a_target, b_target = inverse_kinematics_pcc(
            target_point, a_current, b_current
        )

        a_current = a_initial + smooth_t * (a_target - a_initial)
        b_current = b_initial + smooth_t * (b_target - b_initial)

        # l_current, delta_l_current = f_L1L2L3(a_current, b_current)

        a_trajectory[step] = a_current
        b_trajectory[step] = b_current
        l_trajectory[step] = l_current
        delta_l_trajectory[step] = delta_l_current

        y = f_PCC_ab(a_current, b_current)
        all_points_history[step] = np.array(y)
        end_effector_positions[step] = y[-3:]

        if (step + 1) % 20 == 0 or step == time_steps - 1:
            ee = end_effector_positions[step]
            print(f'  进度 {step+1}/{time_steps} ({100*(step+1)/time_steps:.1f}%), '
                  f'末端 [{ee[0]:.2f}, {ee[1]:.2f}, {ee[2]:.2f}]')

    if save_excel:
        try:
            import pandas as pd
            base_dir = os.path.dirname(os.path.abspath(__file__))
            pd.DataFrame(a_trajectory).to_excel(
                os.path.join(base_dir, 'a_trajectory.xlsx'), index=False
            )
            pd.DataFrame(b_trajectory).to_excel(
                os.path.join(base_dir, 'b_trajectory.xlsx'), index=False
            )
            pd.DataFrame(l_trajectory).to_excel(
                os.path.join(base_dir, 'l_trajectory.xlsx'), index=False
            )
            pd.DataFrame(delta_l_trajectory).to_excel(
                os.path.join(base_dir, 'delta_l_trajectory.xlsx'), index=False
            )
            print('轨迹已保存到 a_trajectory.xlsx, b_trajectory.xlsx 等。')
        except Exception as e:
            print('保存 Excel 失败（需安装 openpyxl）:', e)

    if plot:
        plot_results(
            a_trajectory, b_trajectory, l_trajectory, delta_l_trajectory,
            end_effector_positions, all_points_history, target_point, dt
        )

    err_final = np.linalg.norm(end_effector_positions[-1] - target_point)
    print('轨迹规划完成。')
    print('最终末端位置:', end_effector_positions[-1])
    print('目标位置:', target_point)
    print('位置误差: %.3f mm' % err_final)

    return {
        'a_trajectory': a_trajectory,
        'b_trajectory': b_trajectory,
        'l_trajectory': l_trajectory,
        'delta_l_trajectory': delta_l_trajectory,
        'end_effector_positions': end_effector_positions,
        'all_points_history': all_points_history,
    }


if __name__ == '__main__':
    run(
        target_point=[-40, -40, 230],
        total_time=5.0,
        dt=0.05,
        save_excel=False,
        plot=True,
    )
