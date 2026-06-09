import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import matplotlib
matplotlib.use('Agg')
import time

from PCC import f_PCC_ab


def inverse_kinematics_pcc(target_point, a_current, b_current):
    """逆运动学求解函数（保持原样）"""
    learning_rate = 0.1
    max_iterations = 100
    tolerance = 1e-4

    a = a_current.copy()
    b = b_current.copy()

    for _ in range(max_iterations):
        current_points = f_PCC_ab(a, b)
        current_end = current_points[-3:]

        error = np.array(target_point) - current_end
        if np.linalg.norm(error) < tolerance:
            break

        J = numerical_jacobian(a, b)
        delta = np.linalg.pinv(J) @ error

        a += learning_rate * delta[:3]
        b += learning_rate * delta[3:]

        a = np.clip(a, -np.pi / 2, np.pi / 2)
        b = (b + np.pi) % (2 * np.pi) - np.pi
    # print(f"current_end: {current_end}")
    # print(f"error: {np.linalg.norm(error)}")
    # print(f"[a, b]: {[a, b]}")

    return a, b


def numerical_jacobian(a, b):
    """数值雅可比矩阵计算（保持原样）"""
    eps = 1e-6
    J = np.zeros((3, 6))

    base = f_PCC_ab(a, b)[-3:]

    for i in range(3):
        da = a.copy()
        da[i] += eps
        J[:, i] = (f_PCC_ab(da, b)[-3:] - base) / eps

    for i in range(3):
        db = b.copy()
        db[i] += eps
        J[:, i + 3] = (f_PCC_ab(a, db)[-3:] - base) / eps

    return J


def plot_arm_shape(points, ax):
    x = points[0::3]
    y = points[1::3]
    z = points[2::3]
    ax.plot(x, y, z, 'b-o', linewidth=2, markersize=4)
    ax.plot(x[0], y[0], z[0], 'go', markersize=8)
    ax.plot(x[-1], y[-1], z[-1], 'ro', markersize=8)
    ax.grid(True)


def plot_arm_animation(all_points, target, ax):
    n_frames = min(6, len(all_points))
    idxs = np.round(np.linspace(0, len(all_points) - 1, n_frames)).astype(int)
    colors = cm.rainbow(np.linspace(0, 1, n_frames))

    for i, idx in enumerate(idxs):
        pts = all_points[idx]
        ax.plot(pts[0::3], pts[1::3], pts[2::3],
                '-o', color=colors[i], markersize=3)

    ax.plot(target[0], target[1], target[2],
            'kp', markersize=12, markerfacecolor='yellow')
    ax.grid(True)


def compute_smoothness_metrics(a_traj, b_traj, dt):
    """计算关节角变化的平滑性指标"""
    # 计算角速度（一阶差分）
    a_velocity = np.diff(a_traj, axis=0) / dt
    b_velocity = np.diff(b_traj, axis=0) / dt
    
    # 计算角加速度（二阶差分）
    a_acceleration = np.diff(a_velocity, axis=0) / dt
    b_acceleration = np.diff(b_velocity, axis=0) / dt
    
    # 计算平滑性指标
    # 1. 角速度的最大变化率（越小越平滑）
    a_vel_max_change = np.max(np.abs(a_acceleration))
    b_vel_max_change = np.max(np.abs(b_acceleration))
    
    # 2. 角速度的均方根（RMS）
    a_vel_rms = np.sqrt(np.mean(a_velocity**2))
    b_vel_rms = np.sqrt(np.mean(b_velocity**2))
    
    # 3. 角加速度的均方根（越小越平滑）
    a_acc_rms = np.sqrt(np.mean(a_acceleration**2))
    b_acc_rms = np.sqrt(np.mean(b_acceleration**2))
    
    return {
        'a_vel_max_change': a_vel_max_change,
        'b_vel_max_change': b_vel_max_change,
        'a_vel_rms': a_vel_rms,
        'b_vel_rms': b_vel_rms,
        'a_acc_rms': a_acc_rms,
        'b_acc_rms': b_acc_rms,
        'a_velocity': a_velocity,
        'b_velocity': b_velocity,
        'a_acceleration': a_acceleration,
        'b_acceleration': b_acceleration
    }


def plot_results(a_traj, b_traj, ee_pos, all_points, target, dt, smoothness_metrics=None):
    fig = plt.figure(figsize=(18, 12))

    t = np.arange(len(a_traj)) * dt
    t_vel = np.arange(len(a_traj) - 1) * dt
    t_acc = np.arange(len(a_traj) - 2) * dt

    ax1 = fig.add_subplot(331, projection='3d')
    ax1.plot(ee_pos[:, 0], ee_pos[:, 1], ee_pos[:, 2], 'b-', linewidth=2)
    ax1.plot(*target, 'ro', markersize=10)
    ax1.plot(*ee_pos[0], 'go', markersize=8)
    ax1.grid(True)
    ax1.set_title('ee trajectory')
    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')

    ax2 = fig.add_subplot(332)
    ax2.plot(t, a_traj[:, 0], 'r-', label='a1', linewidth=2)
    ax2.plot(t, a_traj[:, 1], 'g-', label='a2', linewidth=2)
    ax2.plot(t, a_traj[:, 2], 'b-', label='a3', linewidth=2)
    ax2.set_title('a change')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Angle (rad)')
    ax2.legend()
    ax2.grid(True)

    ax3 = fig.add_subplot(333)
    ax3.plot(t, b_traj[:, 0], 'r-', label='b1', linewidth=2)
    ax3.plot(t, b_traj[:, 1], 'g-', label='b2', linewidth=2)
    ax3.plot(t, b_traj[:, 2], 'b-', label='b3', linewidth=2)
    ax3.set_title('b change')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Angle (rad)')
    ax3.legend()
    ax3.grid(True)

    final_pos = ee_pos[-1]
    final_error = np.linalg.norm(final_pos - target)
    ax4 = fig.add_subplot(334)
    ax4.plot(t, np.linalg.norm(ee_pos - target, axis=1), 'k-', linewidth=2)
    ax4.set_title(f'ee error (final: {final_error:.3f} mm)')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Error (mm)')
    ax4.grid(True)

    # 角速度图
    if smoothness_metrics is not None:
        ax5 = fig.add_subplot(335)
        ax5.plot(t_vel, smoothness_metrics['a_velocity'][:, 0], 'r-', label='a1', linewidth=1.5)
        ax5.plot(t_vel, smoothness_metrics['a_velocity'][:, 1], 'g-', label='a2', linewidth=1.5)
        ax5.plot(t_vel, smoothness_metrics['a_velocity'][:, 2], 'b-', label='a3', linewidth=1.5)
        ax5.set_title('a velocity')
        ax5.set_xlabel('Time (s)')
        ax5.set_ylabel('Velocity (rad/s)')
        ax5.legend()
        ax5.grid(True)

        ax6 = fig.add_subplot(336)
        ax6.plot(t_vel, smoothness_metrics['b_velocity'][:, 0], 'r-', label='b1', linewidth=1.5)
        ax6.plot(t_vel, smoothness_metrics['b_velocity'][:, 1], 'g-', label='b2', linewidth=1.5)
        ax6.plot(t_vel, smoothness_metrics['b_velocity'][:, 2], 'b-', label='b3', linewidth=1.5)
        ax6.set_title('b velocity')
        ax6.set_xlabel('Time (s)')
        ax6.set_ylabel('Velocity (rad/s)')
        ax6.legend()
        ax6.grid(True)

        ax7 = fig.add_subplot(337)
        ax7.plot(t_acc, smoothness_metrics['a_acceleration'][:, 0], 'r-', label='a1', linewidth=1.5)
        ax7.plot(t_acc, smoothness_metrics['a_acceleration'][:, 1], 'g-', label='a2', linewidth=1.5)
        ax7.plot(t_acc, smoothness_metrics['a_acceleration'][:, 2], 'b-', label='a3', linewidth=1.5)
        ax7.set_title('a acceleration')
        ax7.set_xlabel('Time (s)')
        ax7.set_ylabel('Acceleration (rad/s²)')
        ax7.legend()
        ax7.grid(True)

        ax8 = fig.add_subplot(338)
        ax8.plot(t_acc, smoothness_metrics['b_acceleration'][:, 0], 'r-', label='b1', linewidth=1.5)
        ax8.plot(t_acc, smoothness_metrics['b_acceleration'][:, 1], 'g-', label='b2', linewidth=1.5)
        ax8.plot(t_acc, smoothness_metrics['b_acceleration'][:, 2], 'b-', label='b3', linewidth=1.5)
        ax8.set_title('b acceleration')
        ax8.set_xlabel('Time (s)')
        ax8.set_ylabel('Acceleration (rad/s²)')
        ax8.legend()
        ax8.grid(True)

    ax9 = fig.add_subplot(339, projection='3d')
    plot_arm_shape(all_points[-1], ax9)
    ax9.set_title('final shape')

    plt.tight_layout()
    plt.savefig('J_PCC_30.png', dpi=150, bbox_inches='tight')


# ================= 主程序 =================
if __name__ == "__main__":
    # 目标点范围
    x_range = (-40, 40)
    y_range = (-40, 40)
    z_range = (210, 230)
    
    # 测试多个随机目标点
    num_test_points = 150  # 测试点数量
    np.random.seed(42)  # 设置随机种子以便复现
    
    # 生成随机目标点
    test_targets = []
    for _ in range(num_test_points):
        x = np.random.uniform(x_range[0], x_range[1])
        y = np.random.uniform(y_range[0], y_range[1])
        z = np.random.uniform(z_range[0], z_range[1])
        test_targets.append(np.array([x, y, z]))
    
    a_initial = np.array([0.1, 0.1, 0.1])
    b_initial = np.zeros(3)
    
    total_time = 5.0
    dt = 0.05
    time_steps = int(total_time / dt)
    
    # 存储所有测试结果
    all_errors = []
    all_smoothness_metrics = []
    
    print(f"开始测试 {num_test_points} 个目标点...")
    print(f"目标点范围: X[{x_range[0]}, {x_range[1]}], Y[{y_range[0]}, {y_range[1]}], Z[{z_range[0]}, {z_range[1]}]")
    print("=" * 80)
    
    t0_total = time.time()
    
    # 测试每个目标点
    for test_idx, target_point in enumerate(test_targets):
        print(f"\n测试点 {test_idx + 1}/{num_test_points}: 目标位置 [{target_point[0]:.2f}, {target_point[1]:.2f}, {target_point[2]:.2f}]")
        
        a_traj = np.zeros((time_steps, 3))
        b_traj = np.zeros((time_steps, 3))
        ee_pos = np.zeros((time_steps, 3))
        all_points = []
        
        t0 = time.time()
        
        # 逆运动学求解
        a_target, b_target = inverse_kinematics_pcc(
            target_point, a_initial, b_initial
        )
        
        # 轨迹规划
        for k in range(time_steps):
            s = (k + 1) / time_steps
            smooth = 10*s**3 - 15*s**4 + 6*s**5
            
            a = a_initial + smooth * (a_target - a_initial)
            b = b_initial + smooth * (b_target - b_initial)
            
            a_traj[k] = a
            b_traj[k] = b
            
            pts = f_PCC_ab(a, b)
            all_points.append(pts)
            ee_pos[k] = pts[-3:]
        
        # 计算最终误差
        final_pos = ee_pos[-1]
        final_error = np.linalg.norm(final_pos - target_point)
        all_errors.append(final_error)
        
        # 计算平滑性指标
        smoothness = compute_smoothness_metrics(a_traj, b_traj, dt)
        all_smoothness_metrics.append(smoothness)
        
        print(f"  最终误差: {final_error:.3f} mm, 用时: {time.time() - t0:.3f} 秒")
        
        # 只绘制第一个测试点的详细结果
        if test_idx == 0:
            plot_results(a_traj, b_traj, ee_pos, all_points, target_point, dt, smoothness)
            print(f"  详细结果已保存到 J_PCC_30.png")
    
    # 统计结果
    print("\n" + "=" * 80)
    print("统计结果:")
    print("=" * 80)
    errors_array = np.array(all_errors)
    mean_error = np.mean(errors_array)
    std_error = np.std(errors_array)
    max_error = np.max(errors_array)
    min_error = np.min(errors_array)
    
    print(f"平均误差: {mean_error:.3f} mm")
    print(f"标准差:   {std_error:.3f} mm")
    print(f"最大误差: {max_error:.3f} mm")
    print(f"最小误差: {min_error:.3f} mm")
    
    # 平滑性统计
    print("\n关节角变化平滑性统计:")
    print("-" * 80)
    a_vel_max_changes = [m['a_vel_max_change'] for m in all_smoothness_metrics]
    b_vel_max_changes = [m['b_vel_max_change'] for m in all_smoothness_metrics]
    a_acc_rms_list = [m['a_acc_rms'] for m in all_smoothness_metrics]
    b_acc_rms_list = [m['b_acc_rms'] for m in all_smoothness_metrics]
    
    print(f"a 角速度最大变化率: 平均 {np.mean(a_vel_max_changes):.4f} rad/s², 最大 {np.max(a_vel_max_changes):.4f} rad/s²")
    print(f"b 角速度最大变化率: 平均 {np.mean(b_vel_max_changes):.4f} rad/s², 最大 {np.max(b_vel_max_changes):.4f} rad/s²")
    print(f"a 角加速度 RMS: 平均 {np.mean(a_acc_rms_list):.4f} rad/s², 最大 {np.max(a_acc_rms_list):.4f} rad/s²")
    print(f"b 角加速度 RMS: 平均 {np.mean(b_acc_rms_list):.4f} rad/s², 最大 {np.max(b_acc_rms_list):.4f} rad/s²")
    
    # 判断平滑性
    print("\n平滑性评估:")
    print("-" * 80)
    if np.mean(a_acc_rms_list) < 0.5 and np.mean(b_acc_rms_list) < 0.5:
        print("✓ 关节角变化非常平滑（角加速度 RMS < 0.5 rad/s²）")
    elif np.mean(a_acc_rms_list) < 1.0 and np.mean(b_acc_rms_list) < 1.0:
        print("✓ 关节角变化较平滑（角加速度 RMS < 1.0 rad/s²）")
    else:
        print("⚠ 关节角变化不够平滑（角加速度 RMS >= 1.0 rad/s²）")
    
    print(f"\n总计算时间: {time.time() - t0_total:.3f} 秒")
    print("=" * 80)


# import numpy as np
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import matplotlib.cm as cm
# import time

# from PCC import f_PCC_ab

# def inverse_kinematics_pcc(target_point, a_current, b_current):
#     """逆运动学求解函数"""
#     # 使用梯度下降法求解逆运动学
#     # 目标：最小化末端位置与目标点的距离
    
#     learning_rate = 0.1    # 学习率
#     max_iterations = 100   # 最大迭代次数
#     tolerance = 1e-3      # 收敛容差
    
#     a = a_current.copy()
#     b = b_current.copy()
    
#     for iter in range(max_iterations):
#         # 计算当前末端位置
#         current_points = f_PCC_ab(a, b)
#         current_end = current_points[-3:]  # 最后3个元素
        
#         # 计算误差
#         error = np.array(target_point) - current_end
#         error_norm = np.linalg.norm(error)
        
#         if error_norm < tolerance:
#             break
        
#         # 数值计算雅可比矩阵
#         J = numerical_jacobian(a, b)
        
#         # 梯度下降更新
#         delta_theta = np.linalg.pinv(J) @ error
        
#         # 分离a和b的更新量
#         delta_a = delta_theta[0:3]
#         delta_b = delta_theta[3:6]
        
#         # 应用更新（带约束）
#         a = a + learning_rate * delta_a
#         b = b + learning_rate * delta_b
        
#         # 参数约束（避免不合理的值）
#         a = np.clip(a, -np.pi/2, np.pi/2)  # 限制弯曲角范围
#         b = (b + np.pi) % (2 * np.pi) - np.pi  # 将偏转角限制在[-pi, pi]
    
#     return a, b

# def numerical_jacobian(a, b):
#     """数值雅可比矩阵计算"""
#     epsilon = 1e-6
#     J = np.zeros((3, 6))
    
#     # 计算当前末端位置
#     points_base = f_PCC_ab(a, b)
#     end_base = points_base[-3:]
    
#     # 对a参数求偏导
#     for i in range(3):
#         a_perturbed = a.copy()
#         a_perturbed[i] = a_perturbed[i] + epsilon
#         points_perturbed = f_PCC_ab(a_perturbed, b)
#         end_perturbed = points_perturbed[-3:]
#         J[:, i] = (end_perturbed - end_base) / epsilon
    
#     # 对b参数求偏导
#     for i in range(3):
#         b_perturbed = b.copy()
#         b_perturbed[i] = b_perturbed[i] + epsilon
#         points_perturbed = f_PCC_ab(a, b_perturbed)
#         end_perturbed = points_perturbed[-3:]
#         J[:, i + 3] = (end_perturbed - end_base) / epsilon
    
#     return J

# def plot_arm_shape(points, ax):
#     """绘制机械臂形态"""
#     x = points[0::3]
#     y = points[1::3]
#     z = points[2::3]
    
#     ax.plot(x, y, z, 'b-o', linewidth=2, markersize=4, markerfacecolor='b')
#     ax.plot(x[0], y[0], z[0], 'go', markersize=8, markerfacecolor='g')
#     ax.plot(x[-1], y[-1], z[-1], 'ro', markersize=8, markerfacecolor='r')
#     ax.grid(True)
#     ax.set_xlabel('X')
#     ax.set_ylabel('Y')
#     ax.set_zlabel('Z')

# def plot_arm_animation(all_points, target, ax):
#     """绘制机械臂运动动画"""
#     n_frames = min(6, len(all_points))
#     frame_indices = np.round(np.linspace(0, len(all_points) - 1, n_frames)).astype(int)
    
#     colors = cm.rainbow(np.linspace(0, 1, n_frames))
    
#     for i, idx in enumerate(frame_indices):
#         points = all_points[idx]
#         x = points[0::3]
#         y = points[1::3]
#         z = points[2::3]
        
#         ax.plot(x, y, z, '-o', color=colors[i], linewidth=1.5, 
#                 markersize=3, label=f'帧{idx}')
    
#     ax.plot(target[0], target[1], target[2], 'kp', markersize=12, 
#             markerfacecolor='yellow', label='目标点')
#     ax.grid(True)
#     ax.legend()

# def plot_results(a_traj, b_traj, ee_positions, all_points, target, dt):
#     """结果绘制函数"""
#     fig = plt.figure(figsize=(15, 10))
    
#     # 子图1：末端执行器轨迹
#     ax1 = fig.add_subplot(231, projection='3d')
#     ax1.plot(ee_positions[:, 0], ee_positions[:, 1], ee_positions[:, 2], 'b-', linewidth=2)
#     ax1.plot([target[0]], [target[1]], [target[2]], 'ro', markersize=10, markerfacecolor='r')
#     ax1.plot([ee_positions[0, 0]], [ee_positions[0, 1]], [ee_positions[0, 2]], 
#              'go', markersize=8, markerfacecolor='g')
#     ax1.grid(True)
#     ax1.set_xlabel('X (mm)')
#     ax1.set_ylabel('Y (mm)')
#     ax1.set_zlabel('Z (mm)')
#     ax1.set_title('末端执行器轨迹')
#     ax1.legend(['轨迹', '目标点', '起点'])
    
#     # 子图2：弯曲角变化
#     ax2 = fig.add_subplot(232)
#     time_vector = np.arange(len(a_traj)) * dt
#     ax2.plot(time_vector, a_traj[:, 0], 'r-', linewidth=2, label='a1')
#     ax2.plot(time_vector, a_traj[:, 1], 'g-', linewidth=2, label='a2')
#     ax2.plot(time_vector, a_traj[:, 2], 'b-', linewidth=2, label='a3')
#     ax2.set_xlabel('时间 (s)')
#     ax2.set_ylabel('弯曲角 (rad)')
#     ax2.set_title('弯曲角变化')
#     ax2.legend()
#     ax2.grid(True)
    
#     # 子图3：偏转角变化
#     ax3 = fig.add_subplot(233)
#     ax3.plot(time_vector, b_traj[:, 0], 'r-', linewidth=2, label='b1')
#     ax3.plot(time_vector, b_traj[:, 1], 'g-', linewidth=2, label='b2')
#     ax3.plot(time_vector, b_traj[:, 2], 'b-', linewidth=2, label='b3')
#     ax3.set_xlabel('时间 (s)')
#     ax3.set_ylabel('偏转角 (rad)')
#     ax3.set_title('偏转角变化')
#     ax3.legend()
#     ax3.grid(True)
    
#     # 子图4：位置误差
#     ax4 = fig.add_subplot(234)
#     error = np.linalg.norm(ee_positions - target, axis=1)
#     ax4.plot(time_vector, error, 'k-', linewidth=2)
#     ax4.set_xlabel('时间 (s)')
#     ax4.set_ylabel('位置误差 (mm)')
#     ax4.set_title('末端位置误差')
#     ax4.grid(True)
    
#     # 子图5：机械臂最终形态
#     ax5 = fig.add_subplot(235, projection='3d')
#     final_points = all_points[-1]
#     plot_arm_shape(final_points, ax5)
#     ax5.set_title('机械臂最终形态')
    
#     # 子图6：机械臂运动动画（关键帧）
#     ax6 = fig.add_subplot(236, projection='3d')
#     plot_arm_animation(all_points, target, ax6)
#     ax6.set_title('机械臂运动关键帧')
    
#     plt.tight_layout()
#     plt.show()

# # 主程序
# if __name__ == "__main__":
#     # 目标点设置
#     target_point = [100, 100, 150]
    
#     # 机械臂初始参数（直臂状态）
#     a_initial = np.array([0.1, 0.1, 0.1])  # 避免除零错误
#     b_initial = np.array([0.0, 0.0, 0.0])
    
#     # 轨迹参数
#     total_time = 5.0      # 总运动时间（秒）
#     dt = 0.05            # 时间步长（秒）
#     time_steps = int(total_time / dt)
    
#     # 存储轨迹数据
#     a_trajectory = np.zeros((time_steps, 3))
#     b_trajectory = np.zeros((time_steps, 3))
#     end_effector_positions = np.zeros((time_steps, 3))
#     all_points_history = []
    
#     # 初始化当前参数
#     a_current = a_initial.copy()
#     b_current = b_initial.copy()
    
#     # 主运动循环
#     print('开始轨迹规划...')
#     start_time = time.time()
    
#     for step in range(time_steps):
#         # 计算当前时间比例 (0到1)
#         t_ratio = (step + 1) / time_steps
        
#         # 平滑过渡函数（五次多项式，保证加速度连续）
#         smooth_t = 10 * t_ratio**3 - 15 * t_ratio**4 + 6 * t_ratio**5
        
#         # 计算目标参数（使用逆运动学）
#         a_target, b_target = inverse_kinematics_pcc(target_point, a_current, b_current)
        
#         # 平滑插值当前参数
#         a_current = a_initial + smooth_t * (a_target - a_initial)
#         b_current = b_initial + smooth_t * (b_target - b_initial)
        
#         # 存储轨迹参数
#         a_trajectory[step, :] = a_current
#         b_trajectory[step, :] = b_current
        
#         # 计算当前机械臂所有点的位置
#         current_points = f_PCC_ab(a_current, b_current)
#         all_points_history.append(current_points)
        
#         # 提取末端执行器位置（最后一段的最后一个点）
#         end_effector_positions[step, :] = current_points[-3:]
        
#         # 显示进度
#         if (step + 1) % 20 == 0:
#             print(f'进度: {t_ratio*100:.1f}%, 末端位置: [{end_effector_positions[step, 0]:.2f}, '
#                   f'{end_effector_positions[step, 1]:.2f}, {end_effector_positions[step, 2]:.2f}]')
    
#     end_time = time.time()
#     print(f'计算时间: {end_time - start_time:.2f}秒')
    
#     # 绘制结果
#     plot_results(a_trajectory, b_trajectory, end_effector_positions, 
#                  all_points_history, target_point, dt)
    
#     print('轨迹规划完成！')
#     print(f'最终末端位置: [{end_effector_positions[-1, 0]:.3f}, {end_effector_positions[-1, 1]:.3f}, {end_effector_positions[-1, 2]:.3f}]')
#     print(f'目标位置: [{target_point[0]:.3f}, {target_point[1]:.3f}, {target_point[2]:.3f}]')
#     print(f'位置误差: {np.linalg.norm(end_effector_positions[-1, :] - target_point):.3f} mm')



# import numpy as np
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import osqp
# from scipy import sparse
# from PCC import f_PCC

# # ================== 系统参数 ==================
# P = 9
# dt = 0.01

# # QP 正则（仅保留高阻尼接近）
# alpha = 0.5
# beta  = 1.0

# x_min = 0
# x_max = 400
# v_max = 5
# a_max = 50

# max_iter = 2000
# tol = 0.1          # mm

# # ====== 接近阶段动力学参数 ======
# e_far = 80.0
# e_near = 5.0
# gain_min = 0.05
# gain_max = 1.0

# # ================== 初始化 ==================
# #x = np.array([80, 80, 80, 160, 160, 160, 240, 240, 240], dtype=float)
# x = np.array([81.5714, 80.1924, 78.2289, 162.6174, 156.7343, 160.6355, 244.3026, 233.8354, 241.8172], dtype=float)
# delta_x_prev = np.zeros(P)

# trajectory_history = []
# error_history = []
# control_history = []
# x_history = []

# # ================== 轨迹定义（只用第一个点） ==================
# z_height = 220
# R = 20

# def traj_fun(s):
#     return np.array([
#         R * np.cos(2 * np.pi * s),
#         R * np.sin(2 * np.pi * s),
#         z_height
#     ])

# num_samples = 500
# s_samples = np.linspace(0, 1, num_samples)
# traj_points_vis = np.array([traj_fun(s) for s in s_samples])

# # target_pos = traj_points_vis[0]   # ⭐ 只到第一个点
# target_pos = np.array([100, 100, 150])

# # ================== 可视化 ==================
# plt.ion()
# fig = plt.figure(figsize=(15, 10))

# ax1 = fig.add_subplot(2, 2, 1, projection='3d')
# # ax1.plot(traj_points_vis[:, 0], traj_points_vis[:, 1],
# #          traj_points_vis[:, 2], 'r', label='Target Trajectory')
# h_robot, = ax1.plot([], [], [], 'b-', linewidth=2)
# h_ee, = ax1.plot([], [], [], 'go')
# h_path, = ax1.plot([], [], [], 'b--')
# ax1.set_title('End-effector Point Reaching')
# ax1.set_box_aspect([1, 1, 1])
# ax1.legend()
# ax1.grid(True)

# ax2 = fig.add_subplot(2, 2, 2)
# h_error, = ax2.plot([], [], 'b-')
# ax2.set_title('Position Error (mm)')
# ax2.grid(True)

# ax3 = fig.add_subplot(2, 2, 3)
# ax3.set_title('Tendon Lengths')
# ax3.grid(True)

# ax4 = fig.add_subplot(2, 2, 4)
# ax4.set_title('Δx')
# ax4.grid(True)

# plt.tight_layout()

# # ================== 雅可比 ==================
# def compute_Jacobian(x, eps=1e-4):
#     y0, *_ = f_PCC(x)
#     ee0 = y0[-3:]
#     J = np.zeros((3, P))
#     for i in range(P):
#         xp = x.copy()
#         xp[i] += eps
#         yp, *_ = f_PCC(xp)
#         ee_p = yp[-3:]
#         J[:, i] = (ee_p - ee0) / eps
#     return J

# # ================== 主循环 ==================
# for step in range(1, max_iter + 1):

#     y, *_ = f_PCC(x)
#     ee = y[-3:]

#     raw_error = target_pos - ee
#     dist = np.linalg.norm(raw_error)

#     trajectory_history.append(ee.copy())
#     error_history.append(dist)

#     # ====== 温和接近（gain 调度） ======
#     gain = np.clip(
#         (dist - e_near) / (e_far - e_near),
#         gain_min,
#         gain_max
#     )
#     error_vec = gain * raw_error

#     # ====== Jacobian ======
#     J = compute_Jacobian(x)

#     # ====== QP 构造 ======
#     H = 2 * (J.T @ J + alpha * np.eye(P) + beta * np.eye(P))
#     g = -2 * (J.T @ error_vec + beta * delta_x_prev)

#     lb = np.maximum(x_min - x, -v_max)
#     ub = np.minimum(x_max - x,  v_max)

#     A = sparse.vstack([
#         sparse.eye(P),
#         -sparse.eye(P)
#     ])
#     u = np.hstack([
#         delta_x_prev + a_max * dt,
#         -(delta_x_prev - a_max * dt)
#     ])
#     l = -np.inf * np.ones_like(u)

#     prob = osqp.OSQP()
#     prob.setup(
#         P=sparse.csc_matrix(H),
#         q=g,
#         A=A,
#         l=l,
#         u=u,
#         verbose=False,
#         polish=True
#     )
#     res = prob.solve()

#     if res.info.status_val == osqp.constant('OSQP_SOLVED'):
#         delta_x = np.clip(res.x, lb, ub)
#     else:
#         delta_x = np.zeros(P)

#     x = np.clip(x + delta_x, x_min, x_max)
#     delta_x_prev = delta_x.copy()

#     control_history.append(delta_x.copy())
#     x_history.append(x.copy())

#     # ====== 可视化 ======
#     robot_x = y[0::3]
#     robot_y = y[1::3]
#     robot_z = y[2::3]
#     h_robot.set_data_3d(robot_x, robot_y, robot_z)
#     h_ee.set_data_3d([ee[0]], [ee[1]], [ee[2]])

#     traj_hist = np.array(trajectory_history)
#     h_path.set_data_3d(traj_hist[:, 0], traj_hist[:, 1], traj_hist[:, 2])

#     h_error.set_data(range(len(error_history)), error_history)
#     ax2.relim()
#     ax2.autoscale_view()

#     ax3.clear()
#     ax3.plot(np.array(x_history))
#     ax3.set_title('Tendon Lengths')
#     ax3.grid(True)

#     ax4.clear()
#     ax4.plot(np.array(control_history))
#     ax4.set_title('Δx')
#     ax4.grid(True)

#     plt.pause(0.001)

#     # ====== 终止条件 ======
#     if dist < tol:
#         print(f"末端已到达目标点，用时 {step} 步")
#         break

# plt.ioff()
# plt.show()
