#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rosbag
import rospy
import pandas as pd
import cv2
import os
import sys
import numpy as np
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
from tqdm import tqdm
from pypcd import pypcd  # 必须安装 pypcd2: pip install pypcd2
from sensor_msgs.msg import Image, Imu, PointCloud2, PointField

# ================= 用户配置区域 =================
# 1. 数据集的根目录
DATASET_PATH = "/home/xingwl/dg/gt_generation/data/test" 

# 2. 输出的 Bag 路径
OUTPUT_BAG_PATH = os.path.join(DATASET_PATH, "20251111_145935.bag")

# 3. 文件名定义
IMU_TXT = "imu.txt"
IMAGE_TXT = "image.txt"
PCD_TXT = "pcd.txt"

# 4. 子文件夹名
IMAGE_FOLDER = "image"
PCD_FOLDER = "pcd"

# 5. ROS Topic 名称 (需与 FAST-LIVO2 配置文件 avia.yaml 一致)
TOPIC_IMU = "/drivers/imu"
TOPIC_IMG = "/drivers/camera/frontmain"
TOPIC_LIDAR = "/drivers/lidar/top"

# 6. Frame ID
FRAME_ID_IMU = "body"
FRAME_ID_IMG = "camera_init"
FRAME_ID_LIDAR = "lidar"

# 7. IMU 单位转换
# 你的数据 Z 轴是 1.0 左右，说明单位是 g，ROS 标准需要 m/s^2
ACC_SCALE = 1.0 
# 你的数据看起来已经是 rad/s 了 (0.04 左右)，通常无需转换。如果是 deg/s 请改为 np.pi/180
GYR_SCALE = 1.0      
# ===========================================

def get_timestamp_from_filename(filename):
    """
    从文件名解析时间戳
    输入: 1760496008.385378.png 或 1760496008.300000.pcd
    输出: 1760496008.385378 (float)
    """
    # 去掉后缀
    name_no_ext = os.path.splitext(filename)[0]
    try:
        return float(name_no_ext)
    except ValueError:
        print(f"错误: 无法从文件名 {filename} 解析时间戳")
        return None

def process_imu(bag, txt_path):
    print(f"正在处理 IMU 数据...")
    if not os.path.exists(txt_path):
        print(f"错误: 找不到 {txt_path}")
        return

    # 读取 txt，跳过以 # 开头的注释行，使用空格分隔
    # 你的数据格式: time acc_x acc_y acc_z gyr_x gyr_y gyr_z
    try:
        df = pd.read_csv(txt_path, sep=r'\s+', comment='#', header=None)
        # 重命名列以便访问
        df.columns = ["time", "ax", "ay", "az", "gx", "gy", "gz"]
    except Exception as e:
        print(f"IMU 读取失败: {e}")
        return

    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="IMU"):
        timestamp = float(row['time'])
        
        imu_msg = Imu()
        imu_msg.header.stamp = rospy.Time.from_sec(timestamp)
        imu_msg.header.frame_id = FRAME_ID_IMU
        
        # 单位转换: g -> m/s^2
        imu_msg.linear_acceleration.x = row['ax'] * ACC_SCALE
        imu_msg.linear_acceleration.y = row['ay'] * ACC_SCALE
        imu_msg.linear_acceleration.z = row['az'] * ACC_SCALE
        
        # 单位转换: rad/s
        imu_msg.angular_velocity.x = row['gx'] * GYR_SCALE
        imu_msg.angular_velocity.y = row['gy'] * GYR_SCALE
        imu_msg.angular_velocity.z = row['gz'] * GYR_SCALE
        
        # 这里的 orientation 通常不需要填充，或者单位四元数 (0,0,0,1)
        imu_msg.orientation.w = 1.0
        
        bag.write(TOPIC_IMU, imu_msg, imu_msg.header.stamp)

def process_image(bag, txt_path, img_folder):
    print(f"正在处理图像数据...")
    if not os.path.exists(txt_path):
        print(f"错误: 找不到 {txt_path}")
        return

    # 读取只有文件名的 txt
    try:
        with open(txt_path, 'r') as f:
            file_list = [line.strip() for line in f if line.strip()]
    except Exception as e:
        print(f"图像列表读取失败: {e}")
        return

    bridge = CvBridge()

    for filename in tqdm(file_list, desc="Image"):
        # 1. 从文件名解析时间戳
        timestamp = get_timestamp_from_filename(filename)
        if timestamp is None: continue

        # 2. 读取图像
        file_path = os.path.join(img_folder, filename)
        if not os.path.exists(file_path):
            print(f"警告: 图片缺失 {file_path}")
            continue

        cv_img = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if cv_img is not None:
            # 3. 转换为 ROS 消息
            img_msg = bridge.cv2_to_imgmsg(cv_img, encoding="bgr8")
            img_msg.header.stamp = rospy.Time.from_sec(timestamp)
            img_msg.header.frame_id = FRAME_ID_IMG
            
            bag.write(TOPIC_IMG, img_msg, img_msg.header.stamp)

from sensor_msgs.msg import PointField

def pypcd_to_ros_msg(pc, header):
    """
    手动将 pypcd 对象转换为 ROS PointCloud2 消息
    避开 pypcd 内部 import sensor_msgs 失败的问题
    """
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = pc.points
    msg.is_bigendian = False
    msg.is_dense = True
    
    # 每一行数据的字节数
    msg.point_step = pc.pc_data.itemsize 
    msg.row_step = msg.point_step * msg.width
    
    # 映射 PCD 数据类型到 ROS PointField 类型
    # ROS type constants:
    # INT8=1, UINT8=2, INT16=3, UINT16=4, INT32=5, UINT32=6, FLOAT32=7, FLOAT64=8
    DATATYPE_MAP = {
        ('I', 1): PointField.INT8,
        ('I', 2): PointField.INT16,
        ('I', 4): PointField.INT32,
        ('U', 1): PointField.UINT8,
        ('U', 2): PointField.UINT16,
        ('U', 4): PointField.UINT32,
        ('F', 4): PointField.FLOAT32,
        ('F', 8): PointField.FLOAT64,
    }

    # 构建 fields
    msg.fields = []
    md = pc.get_metadata() # 获取 PCD 元数据
    offset = 0
    
    for i, field_name in enumerate(md['fields']):
        pf = PointField()
        pf.name = field_name
        pf.offset = offset
        pf.count = md['count'][i]
        
        pcd_type = md['type'][i] # e.g., 'F'
        pcd_size = md['size'][i] # e.g., 4
        
        if (pcd_type, pcd_size) in DATATYPE_MAP:
            pf.datatype = DATATYPE_MAP[(pcd_type, pcd_size)]
        else:
            # 默认回退到 FLOAT32
            pf.datatype = PointField.FLOAT32
            
        msg.fields.append(pf)
        
        # 更新 offset
        offset += pcd_size * pf.count

    # 直接转换 numpy 数据为 bytes
    msg.data = pc.pc_data.tobytes()
    
    return msg

def process_pcd(bag, txt_path, pcd_folder):
    print(f"正在处理点云数据 (保留所有字段)...")
    if not os.path.exists(txt_path):
        print(f"错误: 找不到 {txt_path}")
        return

    try:
        with open(txt_path, 'r') as f:
            file_list = [line.strip() for line in f if line.strip()]
    except Exception as e:
        print(f"PCD 列表读取失败: {e}")
        return

    for filename in tqdm(file_list, desc="LiDAR"):
        # 1. 从文件名解析时间戳
        timestamp = get_timestamp_from_filename(filename)
        if timestamp is None: continue

        file_path = os.path.join(pcd_folder, filename)
        if not os.path.exists(file_path):
            print(f"警告: PCD缺失 {file_path}")
            continue

        try:
            # 2. 读取 PCD
            pc = pypcd.PointCloud.from_path(file_path)
            
            # 3. 构造 Header
            header = rospy.Header()
            header.stamp = rospy.Time.from_sec(timestamp)
            header.frame_id = FRAME_ID_LIDAR
            
            # 4. 【修改处】使用自定义函数转换，替代 pc.to_msg()
            pc2_msg = pypcd_to_ros_msg(pc, header)
            
            # 5. 写入 Bag
            bag.write(TOPIC_LIDAR, pc2_msg, header.stamp)
            
        except Exception as e:
            print(f"处理 PCD {filename} 失败: {e}")

if __name__ == "__main__":
    print(f"输出 Bag 路径: {OUTPUT_BAG_PATH}")
    
    bag = rosbag.Bag(OUTPUT_BAG_PATH, 'w')
    
    try:
        # 1. IMU
        process_imu(bag, os.path.join(DATASET_PATH, IMU_TXT))
        
        # 2. Image
        process_image(bag, os.path.join(DATASET_PATH, IMAGE_TXT), os.path.join(DATASET_PATH, IMAGE_FOLDER))
        
        # 3. LiDAR
        process_pcd(bag, os.path.join(DATASET_PATH, PCD_TXT), os.path.join(DATASET_PATH, PCD_FOLDER))
        
    finally:
        bag.close()
        print("\n转换完成！请使用 'rosbag info' 检查结果。")
