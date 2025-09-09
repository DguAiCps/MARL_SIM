#!/usr/bin/env python3
"""
Isaac Sim 내장 ROS2 테스트 코드
토픽 구독 및 발행 테스트
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray
import threading
import time

class IsaacROS2Tester(Node):
    def __init__(self, num_robots=3):
        super().__init__('isaac_ros2_tester')
        
        self.num_robots = num_robots
        self.robot_poses = {}
        self.robot_odoms = {}
        self.rl_states = []
        
        print(f"🤖 Isaac ROS2 Tester initialized for {num_robots} robots")
        
        # Subscribers (로봇 상태 수신)
        self.pose_subs = []
        self.odom_subs = []
        
        for i in range(num_robots):
            # Pose 구독자
            pose_sub = self.create_subscription(
                PoseStamped, f'turtlebot_{i}/pose',
                lambda msg, robot_id=i: self.pose_callback(msg, robot_id), 10
            )
            self.pose_subs.append(pose_sub)
            
            # Odom 구독자
            odom_sub = self.create_subscription(
                Odometry, f'turtlebot_{i}/odom',
                lambda msg, robot_id=i: self.odom_callback(msg, robot_id), 10
            )
            self.odom_subs.append(odom_sub)
        
        # RL 환경 상태 구독자
        self.states_sub = self.create_subscription(
            Float32MultiArray, 'rl_env/states', self.states_callback, 10
        )
        
        # Publishers (로봇 제어용)
        self.cmd_vel_pubs = []
        for i in range(num_robots):
            pub = self.create_publisher(Twist, f'turtlebot_{i}/cmd_vel', 10)
            self.cmd_vel_pubs.append(pub)
        
        # 토픽 목록 출력 타이머
        self.create_timer(5.0, self.print_available_topics)
        
        # 상태 출력 타이머
        self.create_timer(2.0, self.print_robot_status)
        
        self.get_logger().info("📡 Subscribed to all robot topics")
        self.get_logger().info("Ready to test ROS2 communication!")
        
        # 테스트 메뉴 출력
        self.print_menu()
    
    def pose_callback(self, msg: PoseStamped, robot_id: int):
        """로봇 pose 수신 콜백"""
        self.robot_poses[robot_id] = {
            'position': [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            'orientation': [msg.pose.orientation.x, msg.pose.orientation.y, 
                          msg.pose.orientation.z, msg.pose.orientation.w],
            'timestamp': time.time()
        }
    
    def odom_callback(self, msg: Odometry, robot_id: int):
        """로봇 odom 수신 콜백"""
        self.robot_odoms[robot_id] = {
            'position': [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z],
            'linear_vel': [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z],
            'angular_vel': [msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z],
            'timestamp': time.time()
        }
    
    def states_callback(self, msg: Float32MultiArray):
        """RL 환경 상태 수신 콜백"""
        self.rl_states = msg.data
        self.get_logger().info(f"RL States received: {len(self.rl_states)} values")
    
    def print_available_topics(self):
        """사용 가능한 토픽 목록 출력"""
        print("\n" + "="*60)
        print("📡 AVAILABLE ROS2 TOPICS")
        print("="*60)
        
        topics = self.get_topic_names_and_types()
        for topic, msg_types in topics:
            msg_type = msg_types[0] if msg_types else "unknown"
            print(f"{topic:<35} [{msg_type}]")
        print("="*60)
    
    def print_robot_status(self):
        """로봇 상태 출력"""
        current_time = time.time()
        
        print("\n" + "="*60)
        print("🤖 ROBOT STATUS")
        print("="*60)
        
        for i in range(self.num_robots):
            print(f"Robot {i}:")
            
            # Pose 정보
            if i in self.robot_poses:
                pose = self.robot_poses[i]
                age = current_time - pose['timestamp']
                pos = pose['position']
                print(f"  📍 Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] (age: {age:.1f}s)")
            else:
                print(f"  📍 Position: No data")
            
            # Odom 정보
            if i in self.robot_odoms:
                odom = self.robot_odoms[i]
                age = current_time - odom['timestamp']
                vel = odom['linear_vel']
                ang = odom['angular_vel']
                print(f"  🏃 Linear Vel: [{vel[0]:.2f}, {vel[1]:.2f}, {vel[2]:.2f}]")
                print(f"  🔄 Angular Vel: [{ang[0]:.2f}, {ang[1]:.2f}, {ang[2]:.2f}] (age: {age:.1f}s)")
            else:
                print(f"  🏃 Velocity: No data")
            print()
        
        if self.rl_states:
            print(f"🧠 RL States: {len(self.rl_states)} values")
        
        print("="*60)
    
    def print_menu(self):
        """테스트 메뉴 출력"""
        print("\n" + "🧪 ISAAC ROS2 TEST MENU")
        print("="*50)
        print("이 스크립트는 백그라운드에서 토픽을 구독합니다.")
        print("다른 터미널에서 다음 명령으로 제어하세요:")
        print()
        print("원형 운동 테스트:")
        print("  python -c \"")
        print("import rclpy")
        print("from geometry_msgs.msg import Twist")
        print("rclpy.init()")
        print("node = rclpy.create_node('test_pub')")
        print("pub = node.create_publisher(Twist, 'turtlebot_0/cmd_vel', 10)")
        print("cmd = Twist()")
        print("cmd.linear.x = 0.5")
        print("cmd.angular.z = 0.3")
        print("for i in range(10):")
        print("    pub.publish(cmd)")
        print("    rclpy.spin_once(node, timeout_sec=0.1)")
        print("node.destroy_node()")
        print("rclpy.shutdown()")
        print("  \"")
        print()
        print("또는 Isaac Sim 환경에서 test_rl_env.py 실행하세요!")
        print("="*50)
    
    def send_test_commands(self):
        """테스트용 명령 발행"""
        self.get_logger().info("🚀 Sending test commands...")
        
        for i in range(self.num_robots):
            cmd = Twist()
            cmd.linear.x = 0.3 + i * 0.1  # 각기 다른 속도
            cmd.angular.z = 0.2 + i * 0.1
            self.cmd_vel_pubs[i].publish(cmd)
            self.get_logger().info(f"Sent cmd_vel to robot {i}: v={cmd.linear.x:.1f}, w={cmd.angular.z:.1f}")

def main():
    print("🧪 Isaac Sim ROS2 Tester Starting...")
    
    rclpy.init()
    
    num_robots = 3  # Isaac Sim과 동일하게 설정
    tester = IsaacROS2Tester(num_robots)
    
    # 별도 스레드에서 테스트 명령 발행
    def test_loop():
        time.sleep(10)  # 10초 후 테스트 시작
        while rclpy.ok():
            tester.send_test_commands()
            time.sleep(5)  # 5초마다 테스트 명령 발행
    
    test_thread = threading.Thread(target=test_loop)
    test_thread.daemon = True
    test_thread.start()
    
    try:
        rclpy.spin(tester)
    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user")
    finally:
        tester.destroy_node()
        rclpy.shutdown()
        print("✅ Isaac ROS2 Test completed")

if __name__ == '__main__':
    main()