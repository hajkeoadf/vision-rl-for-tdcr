import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import gym
from   gym import spaces
from   numpy.core.function_base import linspace

from   stable_baselines3.common.env_util import make_vec_env
from   stable_baselines3 import PPO, SAC, TD3
from   stable_baselines3.common.utils import set_random_seed
from   stable_baselines3.sac.policies import MlpPolicy
from   stable_baselines3.common.vec_env import SubprocVecEnv
from   stable_baselines3.common.vec_env.vec_normalize import VecNormalize
from   stable_baselines3.common.callbacks import CheckpointCallback

import math
from random import random
import time

import cv2
import torch

from pybullet_env.BasicEnvironment_pcc import SoftRobotBasicEnvironment
from rgbd_feature_encoder import RgbDepthEncoder


def xyuvpq_to_L(xyuvpq, base=120.0):
    """动作 (x, y, u, v, p, q) 单位 mm -> 绳长 (9,) mm。

    3 段，每段 base=120 mm（与 BasicEnvironment_pcc 一致）:
      段1: l1=base+x, l2=base+y, l3=base-x-y
      段2: l4=base+u, l5=base+v, l6=base-u-v
      段3: l7=base+p, l8=base+q, l9=base-p-q
    """
    xyuvpq = np.asarray(xyuvpq, dtype=np.float64)
    x, y, u, v, p, q = xyuvpq
    return np.array([
        base + x, base + y, base - x - y,
        base + u, base + v, base - u - v,
        base + p, base + q, base - p - q,
    ], dtype=np.float64)


class SoftManipulatorEnv(gym.Env):
    def __init__(
        self,
        gui=True,
        enable_cameras=True,
        show_camera_markers=False,
        use_visual_obs=True,
        vision_only=True,
        max_episode_steps=40,
        target_marker_radius=0.008,
        accumulate_action=True,
        target_xy_range=0.05,
        target_z_range=(0.30, 0.36),
        include_tip_proprio=True,
        visual_feature_dim=64,
        encoder_image_size=(48, 64),
        encoder_device="cpu",
        encoder_weights_path=None,
    ) -> None:
        super(SoftManipulatorEnv, self).__init__()

        self.simTime = 0
        self._gui = gui
        self._enable_cameras = enable_cameras
        self._show_camera_markers = show_camera_markers
        self._use_visual_obs = use_visual_obs
        self._vision_only = vision_only
        self._max_episode_steps = max_episode_steps
        self._target_marker_radius = float(target_marker_radius)
        self._accumulate_action = accumulate_action
        self._target_xy_range = float(target_xy_range)
        self._target_z_range = tuple(target_z_range)
        self._accumulated_action = np.zeros(6, dtype=np.float64)
        self._include_tip_proprio = include_tip_proprio
        self._visual_feature_dim = visual_feature_dim
        self._encoder_device = encoder_device
        self.pos = np.zeros(3, dtype=np.float64)
        self.tip_ori_euler = np.zeros(3, dtype=np.float64)

        if self._vision_only and not self._use_visual_obs:
            raise ValueError("vision_only=True 需要 use_visual_obs=True（纯视觉闭环）")

        self.np_random, _ = gym.utils.seeding.np_random(None)
        self._env = SoftRobotBasicEnvironment(
            body_sphere_radius=0.02,
            number_of_segment=3,
            extension_axis="z",
            enable_gripper=False,
            gui=self._gui,
        )
        self._base_pos = np.array([0, 0, 0])
        self._base_ori = np.array([0, 0, 0])

        if self._enable_cameras:
            self._external_arrow_ids = []
            self._in_hand_arrow_ids = []
            self._in_hand_cam_body_id = None
            self._setup_cameras()

        if self._use_visual_obs:
            if not self._enable_cameras:
                raise ValueError("use_visual_obs=True 需要 enable_cameras=True")
            self._encoder = RgbDepthEncoder(
                feature_dim=self._visual_feature_dim,
                image_size=encoder_image_size,
            )
            self._encoder.eval()
            for param in self._encoder.parameters():
                param.requires_grad = False
            if encoder_weights_path is not None:
                state = torch.load(encoder_weights_path, map_location=self._encoder_device)
                self._encoder.load_state_dict(state)
            self._encoder.to(self._encoder_device)
        else:
            self._encoder = None

        # 初始动作 (x,y,u,v,p,q)=(0,...,0) -> L=[120]*9 伸直
        L0 = xyuvpq_to_L(np.zeros(6, dtype=np.float64))
        self._shape, self._ode_sol = self._env.move_robot_ori(
            action=L0,
            base_pos=self._base_pos,
            base_orin=self._base_ori,
            camera_marker=False,
        )

        if self._show_camera_markers and self._enable_cameras:
            self._update_in_hand_look_arrow()
            self._update_in_hand_camera_marker()
        
        
        # f_PCC 每段 120 mm，3 段伸直末端约 z=0.36 m（由运动学实际计算）
        self._sync_tip_pose_from_env()
        self.distance = 0.0
        self.current_step = 0
        
        # 调整工作空间：缩小并抬高
        # self.ws = self._env.add_a_cube([0,0,0.325], [0.2,0.2,0.15], mass=0, color=[0.,0.4,0.4,0.5])
        
        # PyBullet 主窗口调试视角（仅影响 GUI 窗口，不影响 RGB 相机）
        self._env.bullet.resetDebugVisualizerCamera(
            cameraDistance=0.65,
            cameraYaw=90,
            cameraPitch=0,
            cameraTargetPosition=[0, 0, 0.25],
        )

        self._draw_origin_axes()
        
        self._delta_low  = np.full(6, -5.5, dtype=np.float64)
        self._delta_high = np.full(6,  5.5, dtype=np.float64)
        self.action_space = spaces.Box(low=self._delta_low, high=self._delta_high, dtype="float64")

        obs_dim = 0
        if not self._vision_only:
            obs_dim += 3
        if self._use_visual_obs:
            obs_dim += 2 * self._visual_feature_dim
        if self._include_tip_proprio:
            obs_dim += 6  # tip_pos(3) + tip_ori_euler roll,pitch,yaw(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.reset()

    def _action_to_cable_lengths(self, action):
        action = np.asarray(action, dtype=np.float64)
        if self._accumulate_action:
            self._accumulated_action = np.clip(
                self._accumulated_action + action,
                self._delta_low,
                self._delta_high,
            )
            return xyuvpq_to_L(self._accumulated_action)
        return xyuvpq_to_L(action)

    def _straighten_robot(self):
        self._accumulated_action = np.zeros(6, dtype=np.float64)
        L0 = xyuvpq_to_L(self._accumulated_action)
        shape, ode_sol = self._env.move_robot_ori(
            action=L0,
            base_pos=self._base_pos,
            base_orin=self._base_ori,
            camera_marker=False,
        )
        return shape, ode_sol

    def _is_target_touched(self) -> bool:
        """成功条件：末端头部碰撞球与红色目标球发生接触。"""
        if self._env._marker_ID is None or self._env._head_body_id is None:
            return False
        return self._env.is_tip_in_contact(self._env._marker_ID)

    def _compute_reward(self, prev_distance: float) -> float:
        reward = -self.distance * 200.0
        progress = prev_distance - self.distance
        if progress > 0.0:
            reward += progress * 800.0
        reward += 5.0 * math.exp(-80.0 * (self.distance ** 2))
        if self._is_target_touched():
            reward += 1000.0
        return float(reward)

    def _sync_tip_pose_from_env(self):
        """从底层运动学同步末端位置与世界系欧拉角 (roll, pitch, yaw)。"""
        self.pos = np.asarray(self._ode_sol[:, -1], dtype=np.float64)
        euler = getattr(self._env, "_tip_ori_euler", None)
        if euler is not None:
            self.tip_ori_euler = np.asarray(euler, dtype=np.float64)
            return
        quat = getattr(self._env, "_tip_ori", None)
        if quat is not None:
            self.tip_ori_euler = np.asarray(
                self._env.bullet.getEulerFromQuaternion(quat),
                dtype=np.float64,
            )
            return
        self.tip_ori_euler = np.zeros(3, dtype=np.float64)

    def _tip_proprio_observation(self) -> np.ndarray:
        return np.concatenate(
            [self.pos.astype(np.float32), self.tip_ori_euler.astype(np.float32)]
        )

    def _encode_camera_pair(self, rgb, depth) -> np.ndarray:
        return self._encoder.encode_numpy(rgb, depth, device=self._encoder_device)

    def _visual_observation(self) -> np.ndarray:
        if not self._use_visual_obs:
            return np.empty((0,), dtype=np.float32)

        ext_rgb, ext_depth = self.capture_external_image()
        hand_rgb, hand_depth = self.capture_in_hand_image()
        ext_feat = self._encode_camera_pair(ext_rgb, ext_depth)
        hand_feat = self._encode_camera_pair(hand_rgb, hand_depth)
        return np.concatenate([ext_feat, hand_feat]).astype(np.float32)

    def _clear_debug_lines(self, line_ids):
        p = self._env.bullet
        for lid in line_ids:
            try:
                p.removeUserDebugItem(lid)
            except Exception:
                pass
        line_ids.clear()

    def _draw_look_arrow(self, start, end, color, line_width=3.0):
        """从 start 指向 end 绘制视线箭头，返回 debug line id 列表。"""
        p = self._env.bullet
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1e-9:
            return []

        direction /= length
        ids = []
        ids.append(p.addUserDebugLine(start, end, color, lineWidth=line_width, lifeTime=0))

        head_len = min(0.05, length * 0.2)
        head_base = end - direction * head_len
        if abs(direction[2]) < 0.9:
            perp = np.cross(direction, np.array([0.0, 0.0, 1.0]))
        else:
            perp = np.cross(direction, np.array([0.0, 1.0, 0.0]))
        perp /= np.linalg.norm(perp)
        perp2 = np.cross(direction, perp)
        perp2 /= np.linalg.norm(perp2)
        wing = head_len * 0.45
        for offset in (perp, -perp):
            ids.append(p.addUserDebugLine(end, head_base + offset * wing, color, lineWidth=line_width, lifeTime=0))
        return ids

    def _update_external_look_arrow(self):
        self._clear_debug_lines(self._external_arrow_ids)
        self._external_arrow_ids = self._draw_look_arrow(
            self._external_cam_pos,
            self._external_cam_target,
            color=[0.2, 0.9, 0.2],
            line_width=2.0,
        )

    def _update_in_hand_look_arrow(self):
        self._clear_debug_lines(self._in_hand_arrow_ids)
        cam_pos = getattr(self._env, "_in_hand_camera_pos", None)
        cam_target = getattr(self._env, "_in_hand_camera_target", None)
        if cam_pos is None or cam_target is None:
            return
        self._in_hand_arrow_ids = self._draw_look_arrow(
            cam_pos,
            cam_target,
            color=[1.0, 0.35, 0.1],
            line_width=2.0,
        )

    def _setup_cameras(self):
        """安装固定外部相机（眼在手外）并启用末端手眼相机。

        场景标记说明（show_camera_markers=True 时）:
          - 绿色方块: 外部相机光心位置
          - 绿色箭头: 外部相机视线（pos -> target）
          - 橙色方块: 末端手眼相机位置（与末端位姿一致）
          - 橙色箭头: 末端手眼相机视线（沿末端 +X）
          - 红色半透明球: reach 目标点（reset 时 _set_marker）
          - 原点坐标轴: 细红/绿/蓝 = 世界 X/Y/Z
        """
        self._env._eyeToHand_camera_enabled = True
        self._env._eyeInHand_camera_enabled = True

        # 外部相机侧向平视：与主场景 Y 侧视一致，up 必须为世界 +Z（PyBullet Z-up）
        look_at = np.array([0.0, 0.0, 0.15], dtype=np.float64)
        standoff_y = 0.55
        self._external_cam_pos = np.array([0.0, -standoff_y, 0.15], dtype=np.float64)
        self._external_cam_target = look_at
        self._env._init_camera(
            self._external_cam_pos,
            self._external_cam_target,
            visulize_camera=False,
            near=0.01,
            far=1.5,
            fov=60,
            camera_up=[0.0, 0.0, 1.0],
        )

        if self._gui and self._show_camera_markers:
            self._external_cam_body_id = self._env.add_a_cube_without_collision(
                pos=self._external_cam_pos.tolist(),
                size=[0.03, 0.03, 0.03],
                color=[0.2, 0.85, 0.2, 0.9],
            )
            self._update_external_look_arrow()

    def _update_in_hand_camera_marker(self):
        """末端手眼相机位置用橙色方块标出（位置与姿态同末端）。"""
        if not (self._gui and self._show_camera_markers):
            return
        cam_pos = getattr(self._env, "_in_hand_camera_pos", None)
        cam_orn = getattr(self._env, "_in_hand_camera_orn", None)
        if cam_pos is None:
            return
        if cam_orn is None:
            cam_orn = [0, 0, 0, 1]

        pos = np.asarray(cam_pos, dtype=np.float64).tolist()
        p = self._env.bullet
        if getattr(self, "_in_hand_cam_body_id", None) is not None:
            p.resetBasePositionAndOrientation(self._in_hand_cam_body_id, pos, cam_orn)
            return

        half = 0.01
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half, half, half])
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[half, half, half], rgbaColor=[1.0, 0.55, 0.1, 0.9]
        )
        self._in_hand_cam_body_id = p.createMultiBody(0, shape, vis, pos, cam_orn)

    def _draw_origin_axes(self, length=0.05, radius=0.002):
        """在基座原点绘制小坐标轴：X红 / Y绿 / Z蓝（单位：米）。"""
        o = np.asarray(self._base_pos, dtype=np.float64)
        r = radius
        l = length

        axes = [
            (np.array([l / 2, 0.0, 0.0]), [l, 2 * r, 2 * r], [1.0, 0.0, 0.0, 1.0]),
            (np.array([0.0, l / 2, 0.0]), [2 * r, l, 2 * r], [0.0, 1.0, 0.0, 1.0]),
            (np.array([0.0, 0.0, l / 2]), [2 * r, 2 * r, l], [0.0, 0.0, 1.0, 1.0]),
        ]
        for offset, size, color in axes:
            self._env.add_a_cube_without_collision(
                pos=(o + offset).tolist(),
                size=size,
                color=color,
            )

        self._env.add_a_cube_without_collision(
            pos=o.tolist(),
            size=[4 * r, 4 * r, 4 * r],
            color=[1.0, 1.0, 1.0, 1.0],
        )

    def capture_external_image(self, remove_background=False):
        """眼在手外：固定外部相机 RGB + depth。"""
        if not self._enable_cameras:
            return None, None
        return self._env.capture_image(removeBackground=remove_background)

    def capture_in_hand_image(self):
        """眼在手上：末端手眼相机 RGB + depth（随 move_robot_ori 更新位姿）。"""
        if not self._enable_cameras:
            return None, None
        return self._env.in_hand_camera_capture_image()

    def show_camera_views(self, window_prefix="reacher"):
        """GUI 下调试：并排显示外部相机与手眼相机画面。"""
        self._env.bullet.stepSimulation()
        ext_rgb, ext_depth = self.capture_external_image()
        hand_rgb, hand_depth = self.capture_in_hand_image()
        if ext_rgb is not None:
            disp = cv2.cvtColor(ext_rgb, cv2.COLOR_RGB2BGR)
            cv2.imshow(f"{window_prefix}_external", disp)
            if float(np.mean(ext_rgb)) < 1.0:
                print("[camera] 外部相机画面几乎全黑，请检查 renderer / 相机高度 / far 平面")
        if hand_rgb is not None:
            disp = cv2.cvtColor(hand_rgb, cv2.COLOR_RGB2BGR)
            cv2.imshow(f"{window_prefix}_in_hand", disp)
            if float(np.mean(hand_rgb)) < 1.0:
                print("[camera] 手眼相机画面几乎全黑")
        cv2.waitKey(1)
        return ext_rgb, ext_depth, hand_rgb, hand_depth
        
    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def _reset_robot_straight(self):
        """每回合初将机械臂复位到伸直构型，供闭环逐步逼近目标。"""
        self._shape, self._ode_sol = self._straighten_robot()
        self._sync_tip_pose_from_env()
        if self._show_camera_markers and self._enable_cameras:
            self._update_in_hand_look_arrow()
            self._update_in_hand_camera_marker()

    def observe(self):
        """观测向量。

        vision_only=True（默认）:
          obs = [ext_rgbd_feat(D), hand_rgbd_feat(D), tip_pos(3), tip_ori_euler(3)]
        vision_only=False:
          obs = [desired_pos(3), ext_rgbd_feat(D), hand_rgbd_feat(D), tip_pos(3), tip_ori_euler(3)]
        """
        parts = []
        if not self._vision_only:
            parts.append(self.desired_pos.astype(np.float32))
        if self._use_visual_obs:
            parts.append(self._visual_observation())
        if self._include_tip_proprio:
            parts.append(self._tip_proprio_observation())
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        prev_distance = self.distance
        L = self._action_to_cable_lengths(action)
        self._shape, self._ode_sol = self._env.move_robot_ori(
            action=L,
            base_pos=self._base_pos,
            base_orin=self._base_ori,
            camera_marker=False,
        )

        if self._show_camera_markers and self._enable_cameras:
            self._update_in_hand_look_arrow()
            self._update_in_hand_camera_marker()

        self._sync_tip_pose_from_env()
        self.distance = float(np.linalg.norm(self.pos - self.desired_pos))
        reward = self._compute_reward(prev_distance)

        success = self._is_target_touched()
        self.current_step += 1
        done = success or (self.current_step >= self._max_episode_steps)

        observation = self.observe()
        assert observation.shape == self.observation_space.shape, (
            f"obs shape {observation.shape} != space {self.observation_space.shape}"
        )

        if self._gui:
            print(
                f"step {self.current_step}/{self._max_episode_steps}  "
                f"distance(mm): {self.distance * 1000:.2f}  "
                f"reward: {reward:.2f}  contact: {success}"
            )
            if self._enable_cameras:
                self.show_camera_views()
            self._env._dummy_sim_step(10)

        info = {
            "distance_m": self.distance,
            "distance_mm": self.distance * 1000.0,
            "success": success,
            "is_success": success,
            "contact": success,
            "tip_pos": self.pos.copy(),
            "tip_ori_euler": self.tip_ori_euler.copy(),
            "target_pos": self.desired_pos.copy(),
        }
        if done:
            info["episode"] = {"r": reward, "l": self.current_step}
        if self._use_visual_obs:
            info["visual_feature_dim"] = self._visual_feature_dim
        return observation, reward, done, info

    def reset(self):
        self.current_step = 0

        xy = self._target_xy_range
        z_lo, z_hi = self._target_z_range
        des_x = self.np_random.uniform(low=-xy, high=xy, size=(1,))
        des_y = self.np_random.uniform(low=-xy, high=xy, size=(1,))
        des_z = self.np_random.uniform(low=z_lo, high=z_hi, size=(1,))
        self.desired_pos = np.squeeze(np.array((des_x, des_y, des_z)))

        self._reset_robot_straight()
        self.distance = float(np.linalg.norm(self.pos - self.desired_pos))

        self._env._set_marker(self.desired_pos, radius=self._target_marker_radius)

        observation = self.observe()
        assert observation.shape == self.observation_space.shape, (
            f"obs shape {observation.shape} != space {self.observation_space.shape}"
        )
        return observation

    def close (self):
        print ("Environment is closing....")


def _print_obs_summary(env, obs, title="obs"):
    """打印观测向量结构，便于检查环境设计。"""
    obs = np.asarray(obs, dtype=np.float32)
    print(f"\n--- {title} (shape={obs.shape}, dtype={obs.dtype}) ---")
    offset = 0
    if not env._vision_only:
        print(f"  desired_pos (m): {obs[:3]}  (训练时不应给 policy，仅 debug)")
        offset = 3
    if env._use_visual_obs:
        d = env._visual_feature_dim
        ext_feat = obs[offset:offset + d]
        hand_feat = obs[offset + d:offset + 2 * d]
        print(f"  ext_feat:  shape=({d},)  min={ext_feat.min():.4f}  max={ext_feat.max():.4f}  mean={ext_feat.mean():.4f}")
        print(f"  hand_feat: shape=({d},)  min={hand_feat.min():.4f}  max={hand_feat.max():.4f}  mean={hand_feat.mean():.4f}")
        offset += 2 * d
    if env._include_tip_proprio:
        print(f"  tip_pos (m):       {obs[offset:offset + 3]}")
        print(f"  tip_ori_euler (rad): roll={obs[offset + 3]:.4f} pitch={obs[offset + 4]:.4f} yaw={obs[offset + 5]:.4f}")
    print(f"  vision_only={env._vision_only}  max_episode_steps={env._max_episode_steps}")
    print(f"  action_space: {env.action_space.shape}, low={env.action_space.low}, high={env.action_space.high}")


def run_env_demo(
    gui=True,
    steps=80,
    action_mode="random",
    pause_sec=0.8,
    show_camera_markers=True,
    use_visual_obs=True,
    vision_only=True,
):
    """
    无 policy 调试：检查 PyBullet 场景、双相机、闭环 obs/reward 是否合理。
    """
    print("=" * 60)
    print("SoftManipulatorEnv DEMO（纯视觉闭环，无需 policy）")
    print("=" * 60)

    env = SoftManipulatorEnv(
        gui=gui,
        enable_cameras=True,
        show_camera_markers=show_camera_markers,
        use_visual_obs=use_visual_obs,
        vision_only=vision_only,
        accumulate_action=True,
    )
    print(f"observation_space: {env.observation_space}")
    print(f"action_space:      {env.action_space}")

    obs = env.reset()
    _print_obs_summary(env, obs, title="reset obs")
    print(f"  tip_pos (m):     {env.pos}")
    print(f"  desired_pos (m): {env.desired_pos}")
    print(f"  distance (mm):   {env.distance * 1000:.3f}")

    if gui and env._enable_cameras:
        env.show_camera_views()

    sweep_dims = ["x", "y", "u", "v", "p", "q"]
    sweep_vals = np.linspace(-3.0, 3.0, max(steps // 6, 1))

    for i in range(steps):
        if action_mode == "zero":
            action = np.zeros(env.action_space.shape, dtype=np.float64)
        elif action_mode == "sweep":
            action = np.zeros(6, dtype=np.float64)
            dim = i % 6
            sweep_i = (i // 6) % len(sweep_vals)
            action[dim] = sweep_vals[sweep_i]
        else:
            action = env.action_space.sample()

        obs, reward, done, info = env.step(action)
        L = xyuvpq_to_L(env._accumulated_action if env._accumulate_action else action)

        print(f"\n[step {i + 1}/{steps}] action={np.round(action, 2)}  L(mm)={np.round(L, 1)}")
        print(f"  tip (mm):     {env.pos * 1000}")
        print(f"  target (mm):  {env.desired_pos * 1000}")
        print(f"  distance(mm): {env.distance * 1000:.3f}  reward: {reward:.3f}  done: {done}")

        if done:
            time.sleep(pause_sec)
            obs = env.reset()
            print(f"  -> reset, new target (mm): {env.desired_pos * 1000}")

        if gui:
            if env._enable_cameras:
                env.show_camera_views()
            time.sleep(pause_sec)

    print("\nDemo 结束。若 PyBullet 窗口与两路相机画面正常，说明环境基本可用。")
    env.close()
    cv2.destroyAllWindows()
    return env

    
def make_env(env_id, rank, seed=0):
    """
    Utility function for multiprocessed env.

    :param env_id: (str) the environment ID
    :param num_env: (int) the number of environments you wish to have in subprocesses
    :param seed: (int) the inital seed for RNG
    :param rank: (int) index of the subprocess
    """
    def _init():
        env = SoftManipulatorEnv(
            gui=False,
            enable_cameras=True,
            use_visual_obs=True,
            vision_only=True,
            accumulate_action=True,
        )
        env.seed(seed + rank)
        return env
    set_random_seed(seed)
    return _init

if __name__ =="__main__":
    # MODE: "demo" | "train" | "eval"
    MODE = "train"
    DEMO_ACTION_MODE = "random"   # "zero" | "random" | "sweep"
    DEMO_STEPS = 80
    DEMO_PAUSE_SEC = 0.8

    Train = (MODE == "train")
    num_cpu_core = 10 if Train else 1
    max_epc = 5000_000

    timestr   = time.strftime("%Y%m%d-%H%M%S")
    logdir    = "logs/learnedPolicies/log_"  + timestr

    if MODE == "demo":
        run_env_demo(
            gui=True,
            steps=DEMO_STEPS,
            action_mode=DEMO_ACTION_MODE,
            pause_sec=DEMO_PAUSE_SEC,
            show_camera_markers=True,
            use_visual_obs=True,
            vision_only=True,
        )

    elif Train:
        if num_cpu_core == 1:
            sf_env = SoftManipulatorEnv(
                gui=False,
                enable_cameras=True,
                use_visual_obs=True,
                vision_only=True,
                accumulate_action=True,
            )
        else:
            sf_env = SubprocVecEnv([make_env(i, i) for i in range(num_cpu_core)])

        model = SAC("MlpPolicy", sf_env, verbose=1, tensorboard_log=logdir, device="cuda")

        model.learn(total_timesteps=max_epc,log_interval=100)
        timestr   = time.strftime("%Y%m%d-%H%M%S")
        modelName = "logs/learnedPolicies/model_"+ timestr
        model.save(modelName)
        sf_env.close()
        print(f"finished. The model saved at {modelName}")
    
    else:
        MODEL_PATH = "logs/learnedPolicies/model_20260203-193431"
        sf_env = SoftManipulatorEnv(
            gui=True,
            enable_cameras=True,
            show_camera_markers=True,
            use_visual_obs=True,
            vision_only=True,
            accumulate_action=True,
        )
        model = SAC.load(MODEL_PATH, env=sf_env)

        obs = sf_env.reset()
        for _ in range(50):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, info = sf_env.step(action)
            sf_env._env._dummy_sim_step(1)
            if done:
                print(f"episode done: success={info.get('success')}  dist_mm={info.get('distance_mm'):.2f}")
                time.sleep(1)
                obs = sf_env.reset()
                time.sleep(0.1)
                sf_env._env._dummy_sim_step(1)
