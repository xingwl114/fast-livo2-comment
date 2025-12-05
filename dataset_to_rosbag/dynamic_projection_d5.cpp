#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <limits>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <boost/filesystem.hpp>

namespace fs = boost::filesystem;

using namespace std;
using namespace cv;
using namespace Eigen;

// --- 类型定义 ---
// 点云类型：x, y, z, intensity
typedef pcl::PointXYZI PointT;
typedef pcl::PointCloud<PointT> PointCloud;

// 数据结构
struct Pose
{
    double timestamp;
    Vector3d translation;
    Quaterniond rotation;

    // 获取变换矩阵 T_world_imu
    Eigen::Isometry3d getTransformation() const
    {
        Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
        T.linear() = rotation.toRotationMatrix();
        T.translation() = translation;
        return T;
    }
};

class LidarToImageProjector
{
private:
    // 硬编码的路径
    string odo_file = "/root/catkin_ws/src/FAST-LIVO2/Log/projection/odo.txt";
    string img_folder = "/root/catkin_ws/src/FAST-LIVO2/Log/projection/img";
    string pcd_folder = "/root/catkin_ws/src/FAST-LIVO2/Log/projection/pcd";
    string output_folder = "/root/catkin_ws/src/FAST-LIVO2/Log/projection/output_cumulative"; // 更改输出目录以区分

    // 参数
    Matrix3d K;                       // 相机内参矩阵
    VectorXd dist_coeffs;             // 畸变系数 (注意：原代码是 4 参数)
    Eigen::Isometry3d T_imu_lidar;    // T_imu_lidar
    Eigen::Isometry3d T_camera_lidar; // T_camera_lidar

    // 数据存储
    map<double, Pose> poses_map; // 时间戳到位姿的映射

    // --- 核心常量 ---
    const size_t WINDOW_SIZE = 60;

public:
    LidarToImageProjector()
    {
        // 1. 初始化相机内参和畸变系数 (沿用用户提供的 4 参数)
        K = Matrix3d::Identity();
        dist_coeffs = VectorXd::Zero(5);

        double fx = 1904.6;
        double fy = 1906.1;
        double cx = 1920.2;
        double cy = 1086.2;
        K << fx, 0, cx, 0, fy, cy, 0, 0, 1;
        dist_coeffs << -0.3198, 0.112, 0.000214, 0.00000642, -0.0187; // k1, k2, p1, p2, k3

        // 2. 初始化外参 T_imu_lidar
        T_imu_lidar = Eigen::Isometry3d::Identity();
        Eigen::Matrix3d r_imu_lidar;
        r_imu_lidar << 0.0132938, -0.999912, 0.000171052, 0.999886, 0.0132922, -0.00720056, 0.00719765, 0.000266755, 0.999974;
        Eigen::Vector3d t_imu_lidar;
        t_imu_lidar << -0.14111, 0.188282, 0.793725;
        T_imu_lidar.linear() = r_imu_lidar;
        T_imu_lidar.translation() = t_imu_lidar;

        // 3. 初始化外参 T_camera_lidar
        T_camera_lidar = Eigen::Isometry3d::Identity();
        Eigen::Matrix3d r_camera_lidar;
        r_camera_lidar << 0.00760287, -0.999962, 0.004164, 0.027984, -0.00394973, -0.999601, 0.999579, 0.00771636, 0.0279529;
        Eigen::Vector3d t_camera_lidar;
        t_camera_lidar << -0.0589906, -0.509591, -0.538862;
        T_camera_lidar.linear() = r_camera_lidar;
        T_camera_lidar.translation() = t_camera_lidar;

        // 4. 创建输出文件夹
        fs::create_directories(output_folder);
    }

    // 读取位姿文件
    bool loadOdoFile()
    {
        cout << "正在读取位姿文件: " << odo_file << endl;
        ifstream fin(odo_file);
        if (!fin.is_open())
        {
            cerr << "Failed to open odometry file: " << odo_file << endl;
            return false;
        }

        string line;
        int count = 0;
        while (getline(fin, line))
        {
            if (line.empty() || line[0] == '#')
                continue;
            istringstream iss(line);
            Pose pose;

            if (!(iss >> pose.timestamp))
                continue;
            Vector3d trans;
            if (!(iss >> trans[0] >> trans[1] >> trans[2]))
                continue;
            pose.translation = trans;

            Quaterniond q;
            if (!(iss >> q.w() >> q.x() >> q.y() >> q.z()))
                continue;
            pose.rotation = q;

            poses_map[pose.timestamp] = pose;
            count++;
        }

        fin.close();
        cout << "Loaded " << count << " poses from odometry file." << endl;
        return true;
    }

    // 根据强度值获取颜色
    Vec3b getColorFromIntensity(float intensity)
    {
        int intensity_val = static_cast<int>(intensity);
        intensity_val = max(0, min(255, intensity_val));
        Vec3b color;

        // 简化颜色映射：蓝色->绿色->红色
        if (intensity_val < 85)
        {
            color = Vec3b(255, intensity_val * 3, 0); // 蓝色到青色
        }
        else if (intensity_val < 170)
        {
            color = Vec3b(255 - (intensity_val - 85) * 3, 255, 0); // 青色到绿色
        }
        else
        {
            color = Vec3b(0, 255 - (intensity_val - 170) * 3, 255); // 绿色到红色
        }
        return color;
    }

    // 查找最接近的时间戳
    double findClosestTimestamp(double target_time, const vector<double> &timestamps)
    {
        double closest_time = -1;
        double min_diff = numeric_limits<double>::max();

        for (double ts : timestamps)
        {
            double diff = abs(ts - target_time);
            if (diff < min_diff)
            {
                min_diff = diff;
                closest_time = ts;
            }
        }
        return closest_time;
    }

    // 辅助函数：查找并返回图像时刻的 Pose (最近邻)
    Pose findImagePose(double img_time)
    {
        vector<double> pose_timestamps;
        for (const auto &pair : poses_map)
        {
            pose_timestamps.push_back(pair.first);
        }

        double closest_pose_time = findClosestTimestamp(img_time, pose_timestamps);

        if (closest_pose_time < 0)
        {
            throw runtime_error("No pose found for timestamp");
        }
        return poses_map.at(closest_pose_time);
    }

    /**
     * @brief 投影核心逻辑：加载 PCD 并绘制到目标图像上
     * @param image 目标画布 (会被修改)
     * @param pcd_filename PCD 文件路径
     * @param T_camera_world 目标相机时刻的 World -> Camera 变换
     */
    void projectAndDrawPointCloud(Mat &image, const string &pcd_filename,
                                  const Eigen::Isometry3d &T_camera_world)
    {
        PointCloud::Ptr cloud(new PointCloud);
        if (pcl::io::loadPCDFile<PointT>(pcd_filename, *cloud) == -1)
        {
            return;
        }

        for (const auto &point : *cloud)
        {
            // 假设点在World坐标系 (P_W)
            Vector3d pt_world(point.x, point.y, point.z);

            // 转换到相机坐标系 P_C = T_C_W * P_W
            Vector3d pt_camera = T_camera_world * pt_world;

            // 检查点是否在相机前方 (Zc > 0.1)
            if (pt_camera(2) <= 0.1)
                continue;

            // 归一化相机坐标
            double x = pt_camera(0) / pt_camera(2);
            double y = pt_camera(1) / pt_camera(2);

            const double MAX_NORM_COORD = 1.2;
            if (std::abs(x) > MAX_NORM_COORD || std::abs(y) > MAX_NORM_COORD)
            {
                // 过滤明显在相机视场角 (FOV) 之外的点
                continue;
            }

            // 应用畸变 (使用 4 参数公式)
            double r2 = x * x + y * y;
            double r4 = r2 * r2;
            double r6 = r4 * r2;

            double radial_dist = 1.0 + dist_coeffs(0) * r2 + dist_coeffs(1) * r4 + dist_coeffs(4) * r6;
            double x_distorted = x * radial_dist;
            double y_distorted = y * radial_dist;

            x_distorted += 2 * dist_coeffs(2) * x * y + dist_coeffs(3) * (r2 + 2 * x * x);
            y_distorted += dist_coeffs(2) * (r2 + 2 * y * y) + 2 * dist_coeffs(3) * x * y;

            // 像素坐标
            double u = K(0, 0) * x_distorted + K(0, 2);
            double v = K(1, 1) * y_distorted + K(1, 2);

            // 检查点是否在图像范围内
            if (u >= 0 && u < image.cols - 1 && v >= 0 && v < image.rows - 1)
            {
                Vec3b color = getColorFromIntensity(point.intensity);
                int radius = max(2, static_cast<int>(2.0 / pt_camera(2)));
                cv::circle(image, Point2i(u, v), radius,
                           Scalar(color[0], color[1], color[2]), -1);
            }
        }
    }

    // --- 核心修改函数：滑窗投影 ---
    void processAll()
    {
        cout << "=========================================" << endl;
        cout << "开始处理LiDAR到图像的投影 (滑窗叠加模式)" << endl;
        cout << "图像文件夹: " << img_folder << endl;
        cout << "点云文件夹: " << pcd_folder << endl;
        cout << "输出文件夹: " << output_folder << endl;
        cout << "=========================================" << endl;

        // 1. 文件加载和排序 (沿用原代码的加载和排序逻辑)
        vector<pair<double, string>> image_files;
        vector<pair<double, string>> pcd_files;

        // --- Image Loading ---
        if (!fs::exists(img_folder))
        {
            cerr << "图像文件夹不存在: " << img_folder << endl;
            return;
        }
        for (const auto &entry : fs::directory_iterator(img_folder))
        {
            if (entry.path().extension() == ".png")
            {
                try
                {
                    string stem = entry.path().stem().string();
                    double timestamp = stod(stem);
                    image_files.emplace_back(timestamp, entry.path().string());
                }
                catch (...)
                { /* ignore */
                }
            }
        }
        sort(image_files.begin(), image_files.end());

        // --- PCD Loading ---
        if (!fs::exists(pcd_folder))
        {
            cerr << "点云文件夹不存在: " << pcd_folder << endl;
            return;
        }
        for (const auto &entry : fs::directory_iterator(pcd_folder))
        {
            if (entry.path().extension() == ".pcd")
            {
                try
                {
                    string stem = entry.path().stem().string();
                    double timestamp = stod(stem);
                    pcd_files.emplace_back(timestamp, entry.path().string());
                }
                catch (...)
                { /* ignore */
                }
            }
        }
        sort(pcd_files.begin(), pcd_files.end());

        cout << "找到 " << image_files.size() << " 张图像和 " << pcd_files.size() << " 个点云文件." << endl;
        if (image_files.empty() || pcd_files.empty())
        {
            cerr << "错误: 没有找到图像或点云文件!" << endl;
            return;
        }

        // 2. 核心滑窗逻辑
        const size_t num_images = image_files.size();
        const size_t num_pcds = pcd_files.size();
        const size_t max_loop_count = min(num_images, num_pcds);

        int processed_count = 0;

        // 遍历图像，i 也是点云窗口的起始索引
        for (size_t i = 0; i + WINDOW_SIZE < max_loop_count; i++)
        {
            // A. 确定当前图像和相机变换 T_C_W
            double img_time = image_files[i].first;
            string img_path = image_files[i].second;

            // 1. 查找对应的位姿 (closest match)
            Pose pose;
            try
            {
                pose = findImagePose(img_time);
            }
            catch (const exception &e)
            {
                cerr << "Warning: Skipping image " << img_time << ". " << e.what() << endl;
                continue;
            }

            // 2. 计算当前图像时刻的全局变换 T_camera_world^i
            Eigen::Isometry3d T_world_imu = pose.getTransformation();
            Eigen::Isometry3d T_world_lidar = T_world_imu * T_imu_lidar;
            Eigen::Isometry3d T_lidar_world = T_world_lidar.inverse();
            Eigen::Isometry3d T_camera_world = T_camera_lidar * T_lidar_world; // T_C_W^i (Fixed for this image)

            // 3. 加载图像 i (作为画布)
            Mat image = imread(img_path, IMREAD_COLOR);
            if (image.empty())
                continue;
            Mat projected_image = image.clone();

            // B. 确定点云窗口范围
            const size_t pcd_start_idx = i;
            const size_t pcd_end_idx = min(i + WINDOW_SIZE, num_pcds);

            cout << "[" << i + 1 << "/" << max_loop_count << "] 图像时间: " << fixed << setprecision(6) << img_time
                 << " | 投影点云范围: " << pcd_start_idx + 1 << " - " << pcd_end_idx << " 帧" << endl;

            // C. 遍历窗口内的所有 PCD 文件进行投影
            for (size_t j = pcd_start_idx; j < pcd_end_idx; j++)
            {
                string pcd_path = pcd_files[j].second;

                // 投影和绘制点云 (所有点都使用 T_camera_world^i)
                projectAndDrawPointCloud(projected_image, pcd_path, T_camera_world);
            }

            // D. 保存和显示
            stringstream output_ss;
            output_ss << fixed << setprecision(6) << img_time;
            string output_filename = output_ss.str() + "_projected.png";
            string output_path = output_folder + "/" + output_filename;
            imwrite(output_path, projected_image);
            output_path = output_folder + "/" + output_ss.str() + ".png";
            imwrite(output_path, image.clone());

            processed_count++;
            cout << "Saved: " << output_path << endl;
        }

        cout << "\n=========================================" << endl;
        cout << "处理完成!" << endl;
        cout << "成功处理 " << processed_count << " 帧." << endl;
        cout << "=========================================" << endl;

        destroyAllWindows();
    }

    // 主执行函数
    void run()
    {
        cout << "LiDAR到图像投影器启动..." << endl;
        if (!loadOdoFile())
        {
            cerr << "加载位姿文件失败!" << endl;
            return;
        }
        processAll();
    }
};

int main(int argc, char **argv)
{
    // 创建投影器并运行
    LidarToImageProjector projector;
    projector.run();

    return 0;
}