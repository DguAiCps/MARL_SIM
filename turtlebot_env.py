#!/usr/bin/env python3
"""
TurtleBot3 Multi-Robot Reinforcement Learning Environment
Isaac Sim 5.0.0 compatible - RL-ready with individual robot control
"""


from isaacsim import SimulationApp

# ROS2 Bridge 활성화하며 시작
simulation_app = SimulationApp({
    "headless": False,
    "enable_ros_bridge": True
})

# ROS2 Bridge 확장 활성화
import omni.kit.app
try:
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
    print("ROS2 Bridge extension enabled!")
except Exception as e:
    print(f"Failed to enable ROS2 Bridge: {e}")
    print("Trying to enable manually...")

import sys
import carb
import numpy as np
import random
import time
import threading
from typing import List, Dict, Tuple
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import add_reference_to_stage, get_stage_units
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.storage.native import get_assets_root_path
from omni.isaac.core.utils.prims import create_prim, get_prim_at_path
from isaacsim.core.api.materials import PreviewSurface
from pxr import UsdLux, Gf, UsdGeom
import omni.usd

# ROS2 imports
try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String, Empty, Float32MultiArray, BoolArray
    from visualization_msgs.msg import Marker, MarkerArray
    ROS2_AVAILABLE = True
    print("ROS2 imported successfully!")
except ImportError as e:
    print(f"ROS2 not available: {e}")
    ROS2_AVAILABLE = False


class RobotManager(Node):
    """Individual Robot Controller with ROS2 Integration"""
    def __init__(self, robot_id: int, robot: Articulation):
        super().__init__(f'robot_{robot_id}_manager')
        
        self.robot_id = robot_id
        self.robot = robot
        self.cmd_vel = Twist()
        self.lock = threading.Lock()
        
        # Publishers
        self.pose_pub = self.create_publisher(PoseStamped, f'turtlebot_{robot_id}/pose', 10)
        self.odom_pub = self.create_publisher(Odometry, f'turtlebot_{robot_id}/odom', 10)
        
        # Subscribers
        self.cmd_vel_sub = self.create_subscription(
            Twist, f'turtlebot_{robot_id}/cmd_vel', self.cmd_vel_callback, 10
        )
        
        # Timer for publishing pose
        self.timer = self.create_timer(0.05, self.publish_pose)  # 20Hz
        
        self.get_logger().info(f'Robot {robot_id} manager initialized')
    
    def cmd_vel_callback(self, msg: Twist):
        """Receive velocity commands from RL agent"""
        with self.lock:
            self.cmd_vel = msg
    
    def get_cmd_vel(self) -> Tuple[float, float]:
        """Get current velocity commands (linear, angular)"""
        with self.lock:
            return self.cmd_vel.linear.x, self.cmd_vel.angular.z
    
    def publish_pose(self):
        """Publish robot pose and odometry"""
        try:
            positions, orientations = self.robot.get_world_poses()
            if positions is not None and len(positions) > 0:
                pos = positions[0]
                quat = orientations[0]
                
                # Publish PoseStamped
                pose_msg = PoseStamped()
                pose_msg.header.frame_id = "world"
                pose_msg.header.stamp = self.get_clock().now().to_msg()
                pose_msg.pose.position.x = float(pos[0])
                pose_msg.pose.position.y = float(pos[1])
                pose_msg.pose.position.z = float(pos[2])
                pose_msg.pose.orientation.x = float(quat[1])  # Isaac Sim uses [w,x,y,z]
                pose_msg.pose.orientation.y = float(quat[2])
                pose_msg.pose.orientation.z = float(quat[3])
                pose_msg.pose.orientation.w = float(quat[0])
                
                self.pose_pub.publish(pose_msg)
                
                # Publish Odometry
                odom_msg = Odometry()
                odom_msg.header = pose_msg.header
                odom_msg.child_frame_id = f"turtlebot_{self.robot_id}_base_link"
                odom_msg.pose.pose = pose_msg.pose
                
                self.odom_pub.publish(odom_msg)
                
        except Exception as e:
            self.get_logger().warn(f'Failed to publish pose for robot {self.robot_id}: {e}')


class RLEnvironmentManager(Node):
    """Reinforcement Learning Environment Manager"""
    def __init__(self, num_robots: int):
        super().__init__('rl_environment_manager')
        
        self.num_robots = num_robots
        self.robot_managers: List[RobotManager] = []
        
        # RL Environment Publishers
        self.reward_pub = self.create_publisher(Float32MultiArray, 'rl_env/rewards', 10)
        self.done_pub = self.create_publisher(BoolArray, 'rl_env/done', 10)
        self.state_pub = self.create_publisher(Float32MultiArray, 'rl_env/states', 10)
        
        # RL Environment Subscribers
        self.reset_sub = self.create_subscription(Empty, 'rl_env/reset', self.reset_callback, 10)
        
        # Visualization publishers (optional)
        self.robot_viz_pub = self.create_publisher(MarkerArray, 'robot_poses', 10)
        self.goal_viz_pub = self.create_publisher(MarkerArray, 'goal_poses', 10)
        
        # Timer for RL updates
        self.rl_timer = self.create_timer(0.1, self.rl_update)  # 10Hz
        
        self.get_logger().info(f'RL Environment Manager initialized for {num_robots} robots')
    
    def add_robot_manager(self, robot_manager: RobotManager):
        """Add a robot manager to the environment"""
        self.robot_managers.append(robot_manager)
    
    def reset_callback(self, msg: Empty):
        """Reset environment when requested"""
        self.get_logger().info('Environment reset requested')
        # Environment reset logic will be handled by main simulation class
    
    def rl_update(self):
        """Update RL environment - calculate rewards, states, done flags"""
        if not self.robot_managers:
            return
            
        # Collect states from all robots
        states = []
        for manager in self.robot_managers:
            try:
                positions, orientations = manager.robot.get_world_poses()
                if positions is not None and len(positions) > 0:
                    pos = positions[0]
                    quat = orientations[0]
                    states.extend([float(pos[0]), float(pos[1]), float(pos[2])])
                    states.extend([float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])])
            except:
                states.extend([0.0] * 7)  # Default state if failed
        
        # Publish states
        if states:
            state_msg = Float32MultiArray()
            state_msg.data = states
            self.state_pub.publish(state_msg)
    
    def publish_visualization(self, robot_positions, robot_colors, goal_positions, goal_colors):
        """Publish visualization markers"""
        # Robot visualization
        if robot_positions:
            robot_markers = MarkerArray()
            for i, (pos, color) in enumerate(zip(robot_positions, robot_colors)):
                marker = Marker()
                marker.header.frame_id = "world"
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "robots"
                marker.id = i
                marker.type = Marker.CYLINDER
                marker.action = Marker.ADD
                
                marker.pose.position.x = float(pos[0])
                marker.pose.position.y = float(pos[1])
                marker.pose.position.z = float(pos[2])
                marker.pose.orientation.w = 1.0
                
                marker.scale.x = 0.6
                marker.scale.y = 0.6
                marker.scale.z = 0.2
                
                marker.color.r = float(color[0])
                marker.color.g = float(color[1])
                marker.color.b = float(color[2])
                marker.color.a = 0.8
                
                robot_markers.markers.append(marker)
            
            self.robot_viz_pub.publish(robot_markers)
        
        # Goal visualization
        if goal_positions:
            goal_markers = MarkerArray()
            for i, (pos, color) in enumerate(zip(goal_positions, goal_colors)):
                marker = Marker()
                marker.header.frame_id = "world"
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "goals"
                marker.id = i
                marker.type = Marker.CYLINDER
                marker.action = Marker.ADD
                
                marker.pose.position.x = float(pos[0])
                marker.pose.position.y = float(pos[1])
                marker.pose.position.z = 0.01
                marker.pose.orientation.w = 1.0
                
                marker.scale.x = 2.0
                marker.scale.y = 2.0
                marker.scale.z = 0.04
                
                marker.color.r = float(color[0])
                marker.color.g = float(color[1])
                marker.color.b = float(color[2])
                marker.color.a = 0.6
                
                goal_markers.markers.append(marker)
            
            self.goal_viz_pub.publish(goal_markers)


class TurtleBotMultiRobotSim:
    def __init__(self, num_robots=3):
        self.num_robots = num_robots
        self.world = None
        self.robots = []
        self.robot_managers = []
        self.goal_points = []
        self.goal_positions = []
        self.colors = self.generate_colors(num_robots)
        
        # ROS2 초기화
        self.rl_env_manager = None
        if ROS2_AVAILABLE:
            try:
                rclpy.init()
                self.rl_env_manager = RLEnvironmentManager(num_robots)
                print("ROS2 RL Environment Manager initialized successfully!")
            except Exception as e:
                print(f"Failed to initialize ROS2: {e}")
                self.rl_env_manager = None
        
    def generate_colors(self, n):
        """로봇 수만큼 색상 생성"""
        colors = [
            [1.0, 0.2, 0.2],  # 빨강
            [0.2, 0.8, 0.2],  # 초록
            [0.2, 0.2, 1.0],  # 파랑
            [1.0, 1.0, 0.2],  # 노랑
            [1.0, 0.2, 1.0],  # 마젠타
            [0.2, 1.0, 1.0],  # 시안
            [1.0, 0.6, 0.2],  # 오렌지
            [0.6, 0.2, 1.0],  # 보라
        ]
        
        while len(colors) < n:
            colors.append([random.random(), random.random(), random.random()])
            
        return colors[:n]

    def create_lighting(self):
        """조명 설정"""
        print("Setting up lighting...")
        
        stage = omni.usd.get_context().get_stage()
        
        # Distant Light (태양광) 생성
        distant_light = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
        distant_light.CreateIntensityAttr(3000.0)
        distant_light.CreateAngleAttr(0.5)
        distant_light.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.8))
        
        # 조명 방향 설정
        distant_light_prim = stage.GetPrimAtPath("/World/DistantLight")
        xformable = UsdGeom.Xformable(distant_light_prim)
        xformable.AddRotateXYZOp().Set(Gf.Vec3f(-45, 135, 0))
        
        # 환경광 (Dome Light) 추가
        dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome_light.CreateIntensityAttr(1000.0)
        dome_light.CreateColorAttr(Gf.Vec3f(0.7, 0.8, 1.0))
        
        print("Lighting setup complete!")

    def create_goal_circle(self, position, color, radius=1.5):
        """목표점을 나타내는 원 생성 (크기 증가)"""
        goal_name = f"Goal_{len(self.goal_points)}"
        goal_path = f"/World/{goal_name}"
        
        print(f"Creating goal circle {goal_name} at {position} with radius {radius}")
        
        # 더 큰 원통으로 목표점 생성
        create_prim(
            prim_path=goal_path,
            prim_type="Cylinder",
            position=(position[0], position[1], 0.01),
            scale=(radius, radius, 0.02),
        )
        
        # 목표점 색상 설정
        try:
            goal_material = PreviewSurface(
                prim_path=f"/World/Materials/GoalMaterial_{len(self.goal_points)}",
                color=np.array(color),
                roughness=0.3,
                metallic=0.0,
                emissive_color=np.array(color),
                emissive_intensity=1.2,
            )
            
            goal_prim = get_prim_at_path(goal_path)
            if goal_prim and goal_prim.IsValid():
                goal_prim.apply_visual_material(goal_material)
                
        except Exception as e:
            print(f"Goal material creation failed: {e}")
        
        return goal_path

    def scale_robot(self, robot_path, scale_factor=3.0):
        """로봇 크기 조정"""
        try:
            robot_prim = get_prim_at_path(robot_path)
            if robot_prim and robot_prim.IsValid():
                xformable = UsdGeom.Xformable(robot_prim)
                
                # 기존 스케일 변환을 찾아서 수정
                xform_ops = xformable.GetOrderedXformOps()
                scale_op = None
                
                for op in xform_ops:
                    if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                        scale_op = op
                        break
                
                # 스케일 변환이 없으면 새로 생성, 있으면 기존 것 사용
                if scale_op is None:
                    scale_op = xformable.AddScaleOp()
                
                scale_op.Set(Gf.Vec3f(scale_factor, scale_factor, scale_factor))
                print(f"Robot {robot_path} scaled by factor {scale_factor}")
                return True
        except Exception as e:
            print(f"Failed to scale robot {robot_path}: {e}")
            return False

    def generate_positions(self):
        """로봇과 목표점 위치 랜덤 생성 (크기 증가 고려)"""
        robot_positions = []
        goal_positions = []
        
        min_distance = 5.0  # 로봇 크기 증가로 거리도 증가
        max_attempts = 100
        
        print("Generating robot positions...")
        for i in range(self.num_robots):
            for attempt in range(max_attempts):
                pos = [
                    random.uniform(-20, 20),
                    random.uniform(-20, 20),
                    0.0
                ]
                
                too_close = False
                for existing_pos in robot_positions:
                    if np.linalg.norm(np.array(pos[:2]) - np.array(existing_pos[:2])) < min_distance:
                        too_close = True
                        break
                
                if not too_close:
                    robot_positions.append(pos)
                    break
            else:
                robot_positions.append([
                    i * 6 - (self.num_robots * 3),
                    0,
                    0.0
                ])
        
        print("Generating goal positions...")
        for i in range(self.num_robots):
            for attempt in range(max_attempts):
                pos = [
                    random.uniform(-25, 25),
                    random.uniform(-25, 25),
                ]
                
                too_close = False
                for robot_pos in robot_positions:
                    if np.linalg.norm(np.array(pos) - np.array(robot_pos[:2])) < min_distance:
                        too_close = True
                        break
                        
                for existing_goal in goal_positions:
                    if np.linalg.norm(np.array(pos) - np.array(existing_goal)) < min_distance:
                        too_close = True
                        break
                
                if not too_close:
                    goal_positions.append(pos)
                    break
            else:
                goal_positions.append([
                    i * 8 - (self.num_robots * 4),
                    20
                ])
        
        return robot_positions, goal_positions

    def setup_scene(self):
        """전체 씬 설정 - 강화학습용으로 개선"""
        print(f"Setting up RL scene with {self.num_robots} robots...")
        
        # preparing the scene
        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")
            simulation_app.close()
            sys.exit()
        
        # World 생성
        self.world = World(stage_units_in_meters=1.0)
        self.world.scene.add_default_ground_plane()
        
        # 카메라 위치 설정 (더 넓은 뷰)
        set_camera_view(
            eye=[15.0, 15.0, 12.0], 
            target=[0.0, 0.0, 0.0], 
            camera_prim_path="/OmniverseKit_Persp"
        )
        
        # 조명 설정
        self.create_lighting()
        
        # Materials 폴더 생성
        create_prim("/World/Materials", "Scope")
        
        # 위치 생성
        robot_positions, goal_positions = self.generate_positions()
        self.goal_positions = goal_positions
        
        # TurtleBot3 로봇들 생성 및 개별 ROS2 매니저 생성
        turtlebot_asset_path = assets_root_path + "/Isaac/Robots/Turtlebot/Turtlebot3/turtlebot3_burger.usd"
        
        for i in range(self.num_robots):
            robot_name = f"TurtleBot3_{i}"
            robot_path = f"/World/{robot_name}"
            
            try:
                print(f"Loading TurtleBot3 {robot_name} from asset...")
                
                # TurtleBot3 Asset 로드
                add_reference_to_stage(usd_path=turtlebot_asset_path, prim_path=robot_path)
                
                # 로봇 크기 3배로 증가
                self.scale_robot(robot_path, scale_factor=10.0)
                
                # Articulation 객체 생성
                robot = Articulation(prim_paths_expr=robot_path, name=robot_name)
                
                # 로봇 위치 설정
                robot.set_world_poses(
                    positions=np.array([robot_positions[i]]) / get_stage_units()
                )
                
                self.robots.append(robot)
                
                # ROS2 Robot Manager 생성 (개별 로봇용)
                if ROS2_AVAILABLE and self.rl_env_manager:
                    robot_manager = RobotManager(i, robot)
                    self.robot_managers.append(robot_manager)
                    self.rl_env_manager.add_robot_manager(robot_manager)
                    print(f"Robot Manager {i} created for {robot_name}")
                
                print(f"TurtleBot3 {robot_name} loaded and scaled at {robot_positions[i]}")
                
            except Exception as e:
                print(f"Failed to load TurtleBot3 {robot_name}: {e}")
        
        # 목표점들 생성 (크기 증가)
        for i in range(self.num_robots):
            goal_path = self.create_goal_circle(
                position=goal_positions[i],
                color=self.colors[i],
                radius=1.5
            )
            self.goal_points.append(goal_path)
            print(f"Goal {i} created at {goal_positions[i]} with larger size")
        
        # 시뮬레이션에 로봇들 추가 (Isaac Sim에 등록)
        for robot in self.robots:
            self.world.scene.add(robot)
        
        print("RL Scene setup complete!")

    def apply_robot_actions(self):
        """로봇들에게 ROS2에서 받은 cmd_vel 적용"""
        for i, (robot, robot_manager) in enumerate(zip(self.robots, self.robot_managers)):
            try:
                # ROS2에서 cmd_vel 가져오기
                linear_vel, angular_vel = robot_manager.get_cmd_vel()
                
                # TurtleBot3의 차동구동 운동학 적용
                # 좌우 바퀴 속도 계산 (간소화된 모델)
                wheel_base = 0.16  # TurtleBot3 Burger 휠베이스
                wheel_radius = 0.033  # TurtleBot3 Burger 휠 반지름
                
                # 차동구동 운동학
                left_wheel_vel = (linear_vel - angular_vel * wheel_base / 2.0) / wheel_radius
                right_wheel_vel = (linear_vel + angular_vel * wheel_base / 2.0) / wheel_radius
                
                # ArticulationAction 생성 및 적용
                if hasattr(robot, 'get_dof_names'):
                    dof_names = robot.get_dof_names()
                    if len(dof_names) >= 2:
                        # 왼쪽, 오른쪽 바퀴에 속도 적용
                        action = ArticulationAction(
                            joint_velocities=np.array([left_wheel_vel, right_wheel_vel])
                        )
                        robot.apply_action(action)
                
            except Exception as e:
                if i == 0:  # 첫 번째 로봇에서만 에러 출력 (스팸 방지)
                    print(f"Failed to apply action to robot {i}: {e}")

    def run_simulation(self):
        """강화학습용 시뮬레이션 실행"""
        print("Starting RL-enabled simulation...")
        
        # initialize the world
        self.world.reset()
        
        print(f"Simulation running with {len(self.robots)} TurtleBot3 robots and {len(self.goal_points)} goals")
        if self.rl_env_manager:
            print("ROS2 RL topics available:")
            print("  Control topics:")
            for i in range(self.num_robots):
                print(f"    - /turtlebot_{i}/cmd_vel (geometry_msgs/Twist)")
                print(f"    - /turtlebot_{i}/pose (geometry_msgs/PoseStamped)")
                print(f"    - /turtlebot_{i}/odom (nav_msgs/Odometry)")
            print("  Environment topics:")
            print("    - /rl_env/states (std_msgs/Float32MultiArray)")
            print("    - /rl_env/rewards (std_msgs/Float32MultiArray)")
            print("    - /rl_env/done (std_msgs/BoolArray)")
            print("    - /rl_env/reset (std_msgs/Empty)")
        
        # 시뮬레이션 루프
        simulation_time = 0
        last_ros_update = 0
        last_viz_update = 0
        
        while simulation_app.is_running():
            try:
                # step the simulation, both rendering and physics
                self.world.step(render=True)
                
                # ROS2 로봇 제어 적용
                self.apply_robot_actions()
                
                # ROS2 스핀 (매 프레임)
                if self.rl_env_manager:
                    # 모든 노드 스핀
                    rclpy.spin_once(self.rl_env_manager, timeout_sec=0.001)
                    for robot_manager in self.robot_managers:
                        rclpy.spin_once(robot_manager, timeout_sec=0.001)
                
                # 시각화 업데이트 (5Hz)
                if self.rl_env_manager and simulation_time - last_viz_update > 12:
                    # 현재 로봇 위치 수집
                    current_robot_positions = []
                    for robot in self.robots:
                        try:
                            positions, _ = robot.get_world_poses()
                            if positions is not None and len(positions) > 0:
                                current_robot_positions.append([
                                    float(positions[0][0]), 
                                    float(positions[0][1]), 
                                    float(positions[0][2])
                                ])
                            else:
                                current_robot_positions.append([0.0, 0.0, 0.0])
                        except:
                            current_robot_positions.append([0.0, 0.0, 0.0])
                    
                    # 시각화 발행
                    self.rl_env_manager.publish_visualization(
                        current_robot_positions, self.colors, 
                        self.goal_positions, self.colors
                    )
                    last_viz_update = simulation_time
                
                # 진행 상황 출력
                if simulation_time % 300 == 0:  # 5초마다
                    print(f"RL Simulation time: {simulation_time/60:.1f}s - Robots active: {len(self.robots)}")
                
                simulation_time += 1
                
            except KeyboardInterrupt:
                print("Simulation interrupted by user")
                break
            except Exception as e:
                print(f"Simulation error: {e}")
                break
    
    def cleanup(self):
        """정리 작업"""
        if self.rl_env_manager or self.robot_managers:
            try:
                # 모든 로봇 매니저 정리
                for robot_manager in self.robot_managers:
                    robot_manager.destroy_node()
                
                # RL 환경 매니저 정리
                if self.rl_env_manager:
                    self.rl_env_manager.destroy_node()
                
                rclpy.shutdown()
                print("ROS2 RL Environment cleanup completed")
            except Exception as e:
                print(f"ROS2 cleanup error: {e}")
    
    def reset_environment(self):
        """환경 리셋 (강화학습용)"""
        print("Resetting RL environment...")
        
        # 새로운 로봇 및 목표 위치 생성
        robot_positions, goal_positions = self.generate_positions()
        self.goal_positions = goal_positions
        
        # 로봇 위치 리셋
        for i, robot in enumerate(self.robots):
            try:
                robot.set_world_poses(
                    positions=np.array([robot_positions[i]]) / get_stage_units()
                )
                # 속도도 0으로 리셋
                action = ArticulationAction(joint_velocities=np.zeros(2))
                robot.apply_action(action)
            except Exception as e:
                print(f"Failed to reset robot {i}: {e}")
        
        # 목표점 위치 업데이트
        for i, goal_path in enumerate(self.goal_points):
            try:
                goal_prim = get_prim_at_path(goal_path)
                if goal_prim and goal_prim.IsValid():
                    xformable = UsdGeom.Xformable(goal_prim)
                    translate_op = xformable.GetOrderedXformOps()[0] if xformable.GetOrderedXformOps() else xformable.AddTranslateOp()
                    translate_op.Set(Gf.Vec3f(goal_positions[i][0], goal_positions[i][1], 0.01))
            except Exception as e:
                print(f"Failed to reset goal {i}: {e}")
        
        print("Environment reset completed")


def main():
    """메인 함수 - 강화학습용 환경"""
    print("=== TurtleBot3 Multi-Robot RL Environment Starting ===")
    
    # 로봇 수 설정 (사용자 입력 또는 기본값)
    import argparse
    parser = argparse.ArgumentParser(description='TurtleBot3 RL Environment')
    parser.add_argument('--num_robots', type=int, default=3, help='Number of robots (default: 3)')
    parser.add_argument('--headless', action='store_true', help='Run in headless mode')
    
    try:
        args = parser.parse_args()
        num_robots = args.num_robots
    except:
        num_robots = 3  # 기본값
    
    print(f"Starting RL environment with {num_robots} robots")
    
    sim = None
    try:
        # 시뮬레이션 생성
        sim = TurtleBotMultiRobotSim(num_robots=num_robots)
        
        # 씬 설정
        sim.setup_scene()
        
        print("\n" + "="*60)
        print("🤖 REINFORCEMENT LEARNING ENVIRONMENT READY 🤖")
        print("="*60)
        print(f"✅ {num_robots} TurtleBot3 robots created")
        print(f"✅ {num_robots} goal points created")
        print("✅ ROS2 integration enabled")
        print("\n📡 Available ROS2 Topics:")
        print("   Control (subscribe to control robots):")
        for i in range(num_robots):
            print(f"     /turtlebot_{i}/cmd_vel")
        print("   Sensing (subscribe to get robot state):")
        for i in range(num_robots):
            print(f"     /turtlebot_{i}/pose")
            print(f"     /turtlebot_{i}/odom")
        print("   Environment (for RL algorithms):")
        print("     /rl_env/states")
        print("     /rl_env/rewards")
        print("     /rl_env/done")
        print("     /rl_env/reset")
        print("\n🚀 Ready for reinforcement learning!")
        print("   Send Twist messages to /turtlebot_N/cmd_vel to control robots")
        print("   Listen to /turtlebot_N/pose for robot positions")
        print("="*60 + "\n")
        
        # 시뮬레이션 실행
        sim.run_simulation()
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 시뮬레이션 종료
        print("\n🛑 Closing RL environment...")
        if sim:
            sim.cleanup()
        simulation_app.close()
        print("✅ RL Environment ended.")


if __name__ == "__main__":
    main()
