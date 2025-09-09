#!/usr/bin/env python3
"""
TurtleBot3 RL Environment Test Script
ROS2를 통해 로봇들을 제어하고 상태를 모니터링하는 테스트 코드
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray, BoolArray, Empty
import numpy as np
import time
import threading
from typing import List, Dict


class TurtleBotRLTester(Node):
    def __init__(self, num_robots=3):
        super().__init__('turtlebot_rl_tester')
        
        self.num_robots = num_robots
        self.robot_poses = {}
        self.robot_odoms = {}
        self.rl_states = []
        
        # Publishers (로봇 제어용)
        self.cmd_vel_pubs = []
        for i in range(num_robots):
            pub = self.create_publisher(Twist, f'turtlebot_{i}/cmd_vel', 10)
            self.cmd_vel_pubs.append(pub)
        
        # RL Environment control
        self.reset_pub = self.create_publisher(Empty, 'rl_env/reset', 10)
        
        # Subscribers (로봇 상태 수신용)
        self.pose_subs = []
        self.odom_subs = []
        for i in range(num_robots):
            pose_sub = self.create_subscription(
                PoseStamped, f'turtlebot_{i}/pose', 
                lambda msg, robot_id=i: self.pose_callback(msg, robot_id), 10
            )
            odom_sub = self.create_subscription(
                Odometry, f'turtlebot_{i}/odom',
                lambda msg, robot_id=i: self.odom_callback(msg, robot_id), 10
            )
            self.pose_subs.append(pose_sub)
            self.odom_subs.append(odom_sub)
        
        # RL Environment subscribers
        self.states_sub = self.create_subscription(
            Float32MultiArray, 'rl_env/states', self.states_callback, 10
        )
        
        # Control variables
        self.test_running = False
        self.test_thread = None
        
        self.get_logger().info(f'TurtleBot RL Tester initialized for {num_robots} robots')
        self.get_logger().info('Available test commands:')
        self.get_logger().info('  1. circle_test() - 원형 운동 테스트')
        self.get_logger().info('  2. random_walk_test() - 랜덤 워크 테스트')
        self.get_logger().info('  3. formation_test() - 대형 유지 테스트')
        self.get_logger().info('  4. stop_all() - 모든 로봇 정지')
    
    def pose_callback(self, msg: PoseStamped, robot_id: int):
        """로봇 pose 수신"""
        self.robot_poses[robot_id] = {
            'position': [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            'orientation': [msg.pose.orientation.x, msg.pose.orientation.y, 
                          msg.pose.orientation.z, msg.pose.orientation.w],
            'timestamp': msg.header.stamp
        }
    
    def odom_callback(self, msg: Odometry, robot_id: int):
        """로봇 odometry 수신"""
        self.robot_odoms[robot_id] = {
            'position': [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z],
            'linear_vel': [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z],
            'angular_vel': [msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z]
        }
    
    def states_callback(self, msg: Float32MultiArray):
        """RL 환경 상태 수신"""
        self.rl_states = msg.data
    
    def send_cmd_vel(self, robot_id: int, linear_x: float, angular_z: float):
        """특정 로봇에게 속도 명령 전송"""
        if 0 <= robot_id < len(self.cmd_vel_pubs):
            cmd = Twist()
            cmd.linear.x = linear_x
            cmd.angular.z = angular_z
            self.cmd_vel_pubs[robot_id].publish(cmd)
    
    def stop_all(self):
        """모든 로봇 정지"""
        self.get_logger().info('🛑 Stopping all robots')
        self.test_running = False
        for i in range(self.num_robots):
            self.send_cmd_vel(i, 0.0, 0.0)
    
    def reset_environment(self):
        """환경 리셋"""
        self.get_logger().info('🔄 Resetting environment')
        reset_msg = Empty()
        self.reset_pub.publish(reset_msg)
    
    def print_robot_status(self):
        """로봇 상태 출력"""
        print("\n" + "="*60)
        print("🤖 ROBOT STATUS")
        print("="*60)
        for i in range(self.num_robots):
            if i in self.robot_poses:
                pos = self.robot_poses[i]['position']
                print(f"Robot {i}: pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]")
            else:
                print(f"Robot {i}: No pose data")
        if self.rl_states:
            print(f"RL States: {len(self.rl_states)} values received")
        print("="*60)
    
    def circle_test(self, duration=10):
        """원형 운동 테스트"""
        self.get_logger().info(f'🔄 Starting circle test for {duration} seconds')
        self.test_running = True
        
        def run_test():
            start_time = time.time()
            while self.test_running and (time.time() - start_time) < duration:
                for i in range(self.num_robots):
                    # 각 로봇마다 다른 속도로 원형 운동
                    linear_vel = 0.5 + i * 0.1  # 0.5, 0.6, 0.7, ...
                    angular_vel = 0.3 + i * 0.1  # 0.3, 0.4, 0.5, ...
                    self.send_cmd_vel(i, linear_vel, angular_vel)
                
                time.sleep(0.1)  # 10Hz 제어
            
            self.stop_all()
            self.get_logger().info('✅ Circle test completed')
        
        self.test_thread = threading.Thread(target=run_test)
        self.test_thread.start()
    
    def random_walk_test(self, duration=15):
        """랜덤 워크 테스트"""
        self.get_logger().info(f'🎲 Starting random walk test for {duration} seconds')
        self.test_running = True
        
        def run_test():
            start_time = time.time()
            last_change = 0
            
            while self.test_running and (time.time() - start_time) < duration:
                current_time = time.time() - start_time
                
                # 2초마다 새로운 랜덤 명령
                if current_time - last_change > 2.0:
                    for i in range(self.num_robots):
                        linear_vel = np.random.uniform(-0.8, 0.8)
                        angular_vel = np.random.uniform(-1.0, 1.0)
                        self.send_cmd_vel(i, linear_vel, angular_vel)
                        self.get_logger().info(f'Robot {i}: v={linear_vel:.2f}, w={angular_vel:.2f}')
                    
                    last_change = current_time
                
                time.sleep(0.1)
            
            self.stop_all()
            self.get_logger().info('✅ Random walk test completed')
        
        self.test_thread = threading.Thread(target=run_test)
        self.test_thread.start()
    
    def formation_test(self, duration=20):
        """대형 유지 테스트 (간단한 목표 추종)"""
        self.get_logger().info(f'📐 Starting formation test for {duration} seconds')
        self.test_running = True
        
        def run_test():
            start_time = time.time()
            
            while self.test_running and (time.time() - start_time) < duration:
                # 목표 대형: 직선 형태
                for i in range(self.num_robots):
                    if i in self.robot_poses:
                        current_pos = self.robot_poses[i]['position']
                        
                        # 목표 위치: x축으로 i*3 간격
                        target_x = i * 3.0
                        target_y = 0.0
                        
                        # 간단한 P 제어기
                        error_x = target_x - current_pos[0]
                        error_y = target_y - current_pos[1]
                        
                        # 속도 명령 계산
                        linear_vel = np.clip(0.5 * np.sqrt(error_x**2 + error_y**2), 0, 0.8)
                        angular_vel = np.clip(2.0 * np.arctan2(error_y, error_x), -1.0, 1.0)
                        
                        self.send_cmd_vel(i, linear_vel, angular_vel)
                
                time.sleep(0.1)
            
            self.stop_all()
            self.get_logger().info('✅ Formation test completed')
        
        self.test_thread = threading.Thread(target=run_test)
        self.test_thread.start()


def main():
    print("🧪 TurtleBot3 RL Environment Tester")
    print("="*50)
    
    # ROS2 초기화
    rclpy.init()
    
    # 로봇 수 설정
    num_robots = 3
    tester = TurtleBotRLTester(num_robots)
    
    print(f"✅ Initialized tester for {num_robots} robots")
    print("\n📋 Available commands:")
    print("  1: Circle test (10s)")
    print("  2: Random walk test (15s)")
    print("  3: Formation test (20s)")
    print("  s: Print robot status")
    print("  r: Reset environment")
    print("  q: Quit")
    print("="*50)
    
    # 메인 루프
    try:
        while rclpy.ok():
            # ROS2 스핀
            rclpy.spin_once(tester, timeout_sec=0.1)
            
            # 사용자 입력 처리 (non-blocking)
            try:
                import select
                import sys
                
                if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
                    command = input().strip().lower()
                    
                    if command == '1':
                        tester.circle_test()
                    elif command == '2':
                        tester.random_walk_test()
                    elif command == '3':
                        tester.formation_test()
                    elif command == 's':
                        tester.print_robot_status()
                    elif command == 'r':
                        tester.reset_environment()
                    elif command == 'q':
                        break
                    else:
                        print("❓ Unknown command. Use 1,2,3,s,r,q")
            
            except:
                # Windows에서는 select가 작동하지 않으므로 간단한 루프
                pass
    
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    
    finally:
        print("🧹 Cleaning up...")
        tester.stop_all()
        tester.destroy_node()
        rclpy.shutdown()
        print("✅ Test completed")


if __name__ == '__main__':
    main()