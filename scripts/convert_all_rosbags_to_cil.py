import os
import cv2
import math
import csv
import rclpy
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from rosbag2_py import SequentialReader
from rosbag2_py import StorageOptions, ConverterOptions

bags_folder = '/workspace/turt-slam-nav/bags'
output_base = '/workspace/turt-slam-nav/cil_dataset'
bridge = CvBridge()

def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle

def get_direction_command(odom_msg, target_x=5.0, target_y=0.0):
    pose = odom_msg.pose.pose
    q = pose.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                     1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    dx = target_x - pose.position.x
    dy = target_y - pose.position.y
    angle_to_target = math.atan2(dy, dx)
    angle_diff = normalize_angle(angle_to_target - yaw)

    if abs(angle_diff) < math.radians(15):
        return 'STRAIGHT'
    elif angle_diff > 0:
        return 'LEFT'
    else:
        return 'RIGHT'

def process_bag(bag_dir, output_dir):
    print(f"\n🟢 Procesando bag: {bag_dir}")
    image_dir = os.path.join(output_dir, 'images')
    os.makedirs(image_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, 'labels.csv')
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['image', 'linear_x', 'angular_z', 'command'])

    odom_data = {}
    cmd_data = {}
    image_counter = 0

    storage_options = StorageOptions(uri=bag_dir, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader = SequentialReader()
    reader.open(storage_options, converter_options)
    topic_types = reader.get_all_topics_and_types()
    type_map = {topic.name: topic.type for topic in topic_types}

    while reader.has_next():
        topic, data, t = reader.read_next()
        msg_type = get_message(type_map[topic])
        msg = deserialize_message(data, msg_type)
        time = t / 1e9

        if topic == '/odom':
            odom_data[time] = msg

        elif topic == '/cmd_vel':
            cmd_data[time] = msg

        elif topic in ['/rgb', '/rgb1']:
            closest_time = min(cmd_data.keys(), key=lambda ts: abs(ts - time)) if cmd_data else None
            odom_time = min(odom_data.keys(), key=lambda ts: abs(ts - time)) if odom_data else None

            if not closest_time or not odom_time:
                continue

            cmd = cmd_data[closest_time]
            odom = odom_data[odom_time]

            try:
                cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            except Exception as e:
                print(f"Error decoding image: {e}")
                continue

            camera_suffix = '0' if topic == '/rgb' else '1'
            filename = f"{image_counter:05}_{camera_suffix}.jpg"
            filepath = os.path.join(image_dir, filename)
            cv2.imwrite(filepath, cv_image)

            command = get_direction_command(odom)
            csv_writer.writerow([filename, cmd.linear.x, cmd.angular.z, command])

            if topic == '/rgb1':
                image_counter += 1  # Increment only after the second camera

    csv_file.close()
    print(f"✅ Exportado {image_counter} imágenes a: {output_dir}")

rclpy.init()

for folder in os.listdir(bags_folder):
    folder_path = os.path.join(bags_folder, folder)
    metadata_file = os.path.join(folder_path, 'metadata.yaml')
    if os.path.isdir(folder_path) and os.path.isfile(metadata_file):
        output_dir = os.path.join(output_base, folder)
        process_bag(folder_path, output_dir)

rclpy.shutdown()

