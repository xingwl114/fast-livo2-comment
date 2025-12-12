import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d

# --- 1. 数据加载函数 ---

def load_odometry_data(file_path):
    """
    加载里程计数据文件。
    格式: time px py pz qw qx qy qz
    """
    try:
        # 使用 np.loadtxt 跳过第一行（如果存在）并加载数据
        data = np.loadtxt(file_path, delimiter=' ', comments='#')
        
        # 确保数据至少包含 8 列 (time, px, py, pz, qw, qx, qy, qz)
        if data.shape[1] < 8:
            print(f"错误: 文件 {file_path} 格式不正确，至少需要8列。")
            return None

        # 提取时间、位置和四元数
        odom_data = {
            't': data[:, 0],               # 时间戳
            'pos': data[:, 1:4],           # 位置 (px, py, pz)
            'quat': data[:, 4:8]           # 四元数 (qw, qx, qy, qz)
        }
        print(f"成功加载文件: {file_path}, 共 {len(odom_data['t'])} 个点。")
        return odom_data
    except FileNotFoundError:
        print(f"错误: 文件 {file_path} 未找到。")
        return None
    except Exception as e:
        print(f"加载文件 {file_path} 时发生错误: {e}")
        return None

# --- 2. 数据对齐与插值函数 ---

def interpolate_odometry(ref_data, target_data):
    """
    将 target_data 插值到 ref_data 的时间戳上，以实现同步。
    使用线性插值进行位置插值，Slerp（球面线性插值）进行姿态插值更理想，
    但这里为了简化，我们对四元数的每个分量进行线性插值，最后再归一化。
    """
    ref_times = ref_data['t']
    target_times = target_data['t']
    
    # 找到时间交集，确保插值范围有效
    t_min = max(ref_times[0], target_times[0])
    t_max = min(ref_times[-1], target_times[-1])

    # 只保留交集内的时间戳
    sync_times_mask = (ref_times >= t_min) & (ref_times <= t_max)
    sync_times = ref_times[sync_times_mask]
    
    if len(sync_times) < 2:
        print("错误: 两个数据集的时间戳重叠太少或没有重叠，无法进行有效插值。")
        return None, None

    # 1. 位置插值 (使用 interp1d)
    # 针对 px, py, pz 三个维度分别插值
    interp_pos = interp1d(target_times, target_data['pos'], axis=0, kind='linear')
    sync_target_pos = interp_pos(sync_times)

    # 2. 四元数插值
    # 注意：对四元数分量直接线性插值后需要归一化 (但更推荐 Slerp)
    interp_quat = interp1d(target_times, target_data['quat'], axis=0, kind='linear')
    sync_target_quat = interp_quat(sync_times)
    # 归一化四元数
    sync_target_quat = sync_target_quat / np.linalg.norm(sync_target_quat, axis=1, keepdims=True)

    # 同步后的参考数据
    sync_ref_pos = ref_data['pos'][sync_times_mask]
    sync_ref_quat = ref_data['quat'][sync_times_mask]
    
    # 将同步后的数据打包
    sync_ref = {'t': sync_times, 'pos': sync_ref_pos, 'quat': sync_ref_quat}
    sync_target = {'t': sync_times, 'pos': sync_target_pos, 'quat': sync_target_quat}
    
    print(f"成功同步 {len(sync_times)} 个时间点。")
    return sync_ref, sync_target

# --- 3. 误差计算函数 ---

def calculate_errors(ref_data, target_data):
    """
    计算位置误差（RMSE）和姿态误差（RPY）。
    """
    # 1. 位置误差 (Position Error)
    pos_error_vec = ref_data['pos'] - target_data['pos']
    pos_error_mag = np.linalg.norm(pos_error_vec, axis=1) # 欧氏距离误差 (ATE)
    
    # 均方根误差 (RMSE)
    rmse = np.sqrt(np.mean(pos_error_mag**2))
    
    # 2. 姿态误差 (Orientation Error)
    rpy_errors = []
    
    for i in range(len(ref_data['t'])):
        # 将四元数转换为旋转对象
        r_ref = R.from_quat(ref_data['quat'][i, [1, 2, 3, 0]]) # scpiy quat format: [x, y, z, w]
        r_target = R.from_quat(target_data['quat'][i, [1, 2, 3, 0]])
        
        # 计算旋转差 (R_err = R_ref_inv * R_target)
        r_error = r_ref.inv() * r_target
        
        # 将误差旋转转换为欧拉角 (Roll, Pitch, Yaw)
        # 使用 'xyz' 约定，单位为度 (degrees)
        rpy_err = r_error.as_euler('xyz', degrees=True) 
        rpy_errors.append(rpy_err)

    rpy_errors = np.array(rpy_errors)
    
    print("\n--- 误差统计 ---")
    print(f"位置误差 (ATE) RMSE: {rmse:.4f} 米")
    print(f"姿态误差 (Pitch) 平均绝对误差: {np.mean(np.abs(rpy_errors[:, 0])):.2f} 度")
    print(f"姿态误差 (Roll) 平均绝对误差: {np.mean(np.abs(rpy_errors[:, 1])):.2f} 度")
    print(f"姿态误差 (Yaw) 平均绝对误差: {np.mean(np.abs(rpy_errors[:, 2])):.2f} 度")
    
    return pos_error_vec, rpy_errors

# --- 4. 可视化函数 ---

def plot_results(ref_data, target_data, pos_error_vec, rpy_errors, file1_name, file2_name):
    """
    绘制轨迹对比图和误差图。
    """
    
    # 假设第一个文件是参考 (Reference / Ground Truth)
    ref_label = f"Ref Odom ({file1_name})"
    target_label = f"Target Odom ({file2_name})"
    
    # 创建图表：3x2 布局
    fig = plt.figure(figsize=(15, 12))

    # --- 1. 轨迹俯视图 (X-Y Plane) ---
    ax1 = fig.add_subplot(321)
    ax1.plot(ref_data['pos'][:, 0], ref_data['pos'][:, 1], 'r-', label=ref_label)
    ax1.plot(target_data['pos'][:, 0], target_data['pos'][:, 1], 'b--', label=target_label)
    # 可视化误差（每隔 N 步绘制一条线）
    skip_step = 10 
    for i in range(0, len(ref_data['t']), skip_step):
        ax1.plot([ref_data['pos'][i, 0], target_data['pos'][i, 0]],
                 [ref_data['pos'][i, 1], target_data['pos'][i, 1]], 
                 'k-', alpha=0.2)
    ax1.set_title(f'Top-Down Trajectory Comparison (X-Y)')
    ax1.set_xlabel('X Position (m)')
    ax1.set_ylabel('Y Position (m)')
    ax1.legend()
    ax1.axis('equal') # 保证 X Y 轴比例一致

    # --- 2. X, Y, Z 相对位置误差随时间变化图 (dx, dy, dz) ---
    ax2 = fig.add_subplot(322)
    # pos_error_vec 包含了 ref_pos - target_pos 的结果
    # 误差 X 分量 (dx)
    ax2.plot(ref_data['t'], pos_error_vec[:, 0], 'r-', label='Position Error $d_x$')
    # 误差 Y 分量 (dy)
    ax2.plot(ref_data['t'], pos_error_vec[:, 1], 'g-', label='Position Error $d_y$')
    # 误差 Z 分量 (dz)
    ax2.plot(ref_data['t'], pos_error_vec[:, 2], 'b-', label='Position Error $d_z$')

    ax2.set_title('Relative Position Error Components vs. Time ($d_x, d_y, d_z$)')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Error (m)')
    ax2.legend(loc='upper right', ncol=1) # 调整图例位置以避免遮挡曲线

    # --- 3. 位置绝对误差 (ATE) 随时间变化图 ---
    ax3 = fig.add_subplot(323)
    ate = np.linalg.norm(pos_error_vec, axis=1)
    ax3.plot(ref_data['t'], ate, 'k-')
    ax3.set_title('Absolute Trajectory Error (ATE) Magnitude')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Error (m)')
    
    # --- 4-6. 姿态 (Roll, Pitch, Yaw) 误差随时间变化图 ---
    ax4 = fig.add_subplot(324)
    ax4.plot(ref_data['t'], rpy_errors[:, 0], 'r-')
    ax4.set_title('Pitch Error (Degrees)')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Error (deg)')

    ax5 = fig.add_subplot(325)
    ax5.plot(ref_data['t'], rpy_errors[:, 1], 'g-')
    ax5.set_title('Roll Error (Degrees)')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Error (deg)')

    ax6 = fig.add_subplot(326)
    ax6.plot(ref_data['t'], rpy_errors[:, 2], 'b-')
    ax6.set_title('Yaw Error (Degrees)')
    ax6.set_xlabel('Time (s)')
    ax6.set_ylabel('Error (deg)')

    plt.tight_layout()
    plt.show()

# --- 5. 主执行逻辑 ---

if __name__ == '__main__':
    # ----------------------------------------------------
    #  TODO: 修改这里的文件路径和名称
    # ----------------------------------------------------
    
    # 假设 odom_ref.txt 是参考轨迹 (例如 LiDAR SLAM, VIO, 或者 Ground Truth)
    file1_path = 'odo_vio.txt'
    file2_path = 'odo_vio_new.txt' 
    
    # ----------------------------------------------------
    
    # 1. 加载数据
    data1 = load_odometry_data(file1_path)
    data2 = load_odometry_data(file2_path)
    
    if data1 is None or data2 is None:
        exit()

    # 2. 数据对齐 (将 data2 插值到 data1 的时间戳上)
    # 注意：如果两个文件时间戳完全一致，这一步可以跳过，但通常需要对齐
    synced_ref, synced_target = interpolate_odometry(data1, data2)
    
    if synced_ref is None:
        exit()
        
    # 3. 计算误差
    pos_error, rpy_error = calculate_errors(synced_ref, synced_target)
    
    # 4. 可视化结果
    plot_results(synced_ref, synced_target, pos_error, rpy_error, 
                 file1_path, file2_path)