import os
import glob
import subprocess
import re
from typing import List, Dict, Tuple

def create_alternating_video(
    input_dir: str, 
    output_filename: str,  
    fps: int = 10,
    projected_suffix: str = '_ocv_8p_projected.png'
):
    """
    筛选并按时间戳交替合并原始图和投影图来合成视频。
    """
    
    # --- 0. 初始化和路径设置 ---
    output_video = os.path.join(input_dir, output_filename)
    original_suffix = '.png' # 原始图的后缀
    
    print(f"--- 视频合成任务开始 (交替模式) ---")
    print(f"输入文件夹: {input_dir}")
    print(f"输出路径: {output_video}")
    
    # 1. 筛选文件并按时间戳分组
    # 存储 {时间戳: {'original': path, 'projected': path}}
    grouped_files: Dict[float, Dict[str, str]] = {}
    
    # 匹配时间戳的正则表达式，提取前面的浮点数
    # (\\d+\\.\\d+) 匹配时间戳, (.*) 匹配后缀
    pattern = re.compile(r'(\d+\.\d+)(.*)\.png$')

    for full_path in glob.glob(os.path.join(input_dir, '*.png')):
        filename = os.path.basename(full_path)
        match = pattern.match(filename)
        
        if match:
            timestamp = float(match.group(1))
            suffix_part = match.group(2)
            
            if timestamp not in grouped_files:
                grouped_files[timestamp] = {'original': None, 'projected': None}
            
            # 区分文件类型
            if suffix_part == projected_suffix.replace('.png', ''):
                grouped_files[timestamp]['projected'] = full_path
            elif suffix_part == '':
                grouped_files[timestamp]['original'] = full_path

    # 2. 筛选有效时间戳并构建播放列表
    final_playlist: List[str] = []
    valid_timestamps = sorted(grouped_files.keys())
    
    for ts in valid_timestamps:
        files = grouped_files[ts]
        
        # 确保原始图和投影图都存在
        if files['original'] and files['projected']:
            # 按照：原始图 -> 投影图 的顺序交替加入列表
            final_playlist.append(files['original'])
            final_playlist.append(files['projected'])
        else:
            print(f"警告: 时间戳 {ts} 缺少匹配的图片，跳过。")


    if not final_playlist:
        print("错误: 未找到完整匹配的交替图像序列。")
        return

    print(f"找到 {len(final_playlist)} 张图片进行合成 ( {len(final_playlist) // 2} 个完整时间步)。")

    # 3. 创建 FFmpeg 输入文件列表 (list.txt)
    list_file_path = os.path.join(input_dir, 'input_list_alt.txt')
    with open(list_file_path, 'w') as f:
        for path in final_playlist:
            # FFmpeg 格式: file 'full/path/to/image.png'
            f.write(f"file '{path}'\n")

    # 4. 调用 FFmpeg 进行合成
    command = [
        'ffmpeg',
        '-f', 'concat', 
        '-safe', '0',
        '-r', str(fps),        # 设置输入帧率
        '-i', list_file_path,  # 指定输入列表文件
        '-vcodec', 'libx264',
        '-pix_fmt', 'yuv420p', 
        '-y',                  
        output_video           
    ]

    print("\n--- 执行 FFmpeg 命令 ---")
    try:
        subprocess.run(command, check=True)
        print("\n--- 成功完成 ---")
        print(f"视频已保存至: {output_video}")
        os.remove(list_file_path)
    except subprocess.CalledProcessError as e:
        print(f"错误: FFmpeg 执行失败。请检查FFmpeg是否已安装且输入文件是否有效。")
        print(f"错误信息: {e}")
    except FileNotFoundError:
        print("错误: 找不到 FFmpeg 命令。请确保 FFmpeg 已安装并添加到系统 PATH 中。")

if __name__ == '__main__':
    # ----------------------------------------------------
    # 配置区域
    # ----------------------------------------------------
    
    # 步骤 1: 设置包含图片的文件夹路径 (请务必修改此路径)
    INPUT_FOLDER = '/home/xingwl/workspace/fast_livo2_docker/src/FAST-LIVO2/Log/projection/output_cumulative_4/5' 
    
    # 步骤 2: 设置输出视频的文件名
    OUTPUT_FILENAME = 'alternating_projected_result.mp4'
    
    # 步骤 3: 设置帧率 
    FRAME_RATE = 2 
    
    # 步骤 4: 指定投影图的后缀 (原始图默认为 .png)
    PROJECTED_SUFFIX = '_ocv_8p_projected.png'
    
    # ----------------------------------------------------
    # 执行
    # ----------------------------------------------------
    create_alternating_video(
        input_dir=INPUT_FOLDER,
        output_filename=OUTPUT_FILENAME,
        fps=FRAME_RATE,
        projected_suffix=PROJECTED_SUFFIX
    )