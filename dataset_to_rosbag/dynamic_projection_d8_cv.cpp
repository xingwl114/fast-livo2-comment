#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <limits>
#include <iomanip>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp> // 用于Eigen和OpenCV之间的矩阵转换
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

// 数据结构：位姿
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
    string output_folder = "/root/catkin_ws/src/FAST-LIVO2/Log/projection/output_cumulative";

    // 参数 (Eigen)
    Matrix3d K;                       // 相机内参矩阵
    VectorXd dist_coeffs_5;           // 5参数畸变系数
    VectorXd dist_coeffs_8;           // 8参数畸变系数
    Eigen::Isometry3d T_imu_lidar;    // T_imu_lidar (IMU到LiDAR的外参)
    Eigen::Isometry3d T_camera_lidar; // T_camera_lidar (LiDAR到Camera的外参)

    // 参数 (OpenCV)
    Mat K_cv;           // 相机内参矩阵 (OpenCV Mat格式)
    Mat dist_coeffs_cv; // 畸变系数 (OpenCV Mat格式)

    // 标志位
    bool use_8_params;                  // 切换标志：true使用8参数，false使用5参数
    bool use_opencv_distortion = false; // 切换标志：true使用OpenCV接口，false使用自定义公式

    // 数据存储
    map<double, Pose> poses_map; // 时间戳到位姿的映射

    // --- 核心常量 ---
    const size_t WINDOW_SIZE = 1;

public:
    LidarToImageProjector(bool use_8_params = true, bool use_opencv = false)
        : use_8_params(use_8_params), use_opencv_distortion(use_opencv)
    {
        // 1. 初始化相机内参
        K = Matrix3d::Identity();
        double fx = 1904.6;
        double fy = 1906.1;
        double cx = 1920.2;
        double cy = 1086.2;
        K << fx, 0, cx, 0, fy, cy, 0, 0, 1;
        // eigen2cv(K, K_cv); // 转换为 OpenCV 格式
        K_cv = Mat::zeros(3, 3, CV_64F);
        K_cv.at<double>(0, 0) = 1904.6; // k1
        K_cv.at<double>(0, 2) = 1920.2; // k2
        K_cv.at<double>(1, 1) = 1906.1; // p1
        K_cv.at<double>(1, 2) = 1086.2; // p2
        K_cv.at<double>(2, 2) = 1.0;    // k3

        // 2. 初始化畸变系数 (Eigen)
        // 5参数畸变系数 [k1, k2, p1, p2, k3]
        dist_coeffs_5 = VectorXd::Zero(5);
        dist_coeffs_5 << -3.1979999999999997e-01, 1.1200000000000000e-01,
            2.1484999999999999e-04, 6.4215000000000003e-06,
            -1.8700000000000001e-02;

        // 8参数畸变系数 [k1, k2, p1, p2, k3, k4, k5, k6]
        dist_coeffs_8 = VectorXd::Zero(8);
        dist_coeffs_8 << 0.4268041187, -0.0722397466,
            -0.0000236330, 0.0000193816,
            -0.0067210482, 0.7892442042,
            -0.0073003206, -0.0299974709;

        // 3. 初始化外参 T_imu_lidar
        T_imu_lidar = Eigen::Isometry3d::Identity();
        Eigen::Matrix3d r_imu_lidar;
        r_imu_lidar << 0.0132938, -0.999912, 0.000171052, 0.999886, 0.0132922, -0.00720056, 0.00719765, 0.000266755, 0.999974;
        Eigen::Vector3d t_imu_lidar;
        t_imu_lidar << -0.14111, 0.188282, 0.793725;
        T_imu_lidar.linear() = r_imu_lidar;
        T_imu_lidar.translation() = t_imu_lidar;

        // 4. 初始化外参 T_camera_lidar
        T_camera_lidar = Eigen::Isometry3d::Identity();
        Eigen::Matrix3d r_camera_lidar;
        r_camera_lidar << 0.00760287, -0.999962, 0.004164, 0.027984, -0.00394973, -0.999601, 0.999579, 0.00771636, 0.0279529;
        Eigen::Vector3d t_camera_lidar;
        t_camera_lidar << -0.0589906, -0.509591, -0.538862;
        T_camera_lidar.linear() = r_camera_lidar;
        T_camera_lidar.translation() = t_camera_lidar;

        // 5. 初始化 OpenCV 畸变参数 Mat 并创建输出文件夹
        setDistortionModel(use_8_params);
        // 6. 创建文件夹
        if (fs::exists(output_folder))
        {
            cout << "Output folder " << output_folder << " already exists. Clearing contents..." << endl;
            // 递归删除整个目录及其所有内容
            try
            {
                // 先尝试删除，然后重新创建，这是最保险的清空方法
                fs::remove_all(output_folder);
            }
            catch (const fs::filesystem_error &e)
            {
                cerr << "Error clearing output directory: " << e.what() << endl;
                // 如果删除失败，可能需要退出或尝试清空子项（这里选择退出以避免后续错误）
                // return; // 在构造函数中不能直接return，请确保在try/catch块中处理错误
            }
        }
        // 确保目录存在 (无论是新建还是重新创建)
        if (!fs::create_directories(output_folder))
        {
            // 如果创建失败，抛出错误或打印警告
            cerr << "Warning: Could not create output directory: " << output_folder << endl;
        }
        else
        {
            cout << "Output folder created/ready: " << output_folder << endl;
        }
    }

    // 设置使用5参数还是8参数模型
    void setDistortionModel(bool use_8_params)
    {
        this->use_8_params = use_8_params;
        // cout << "畸变参数模型切换为: " << (use_8_params ? "8参数模型" : "5参数模型") << endl;

        // 更新 OpenCV Mat 参数
        if (use_8_params)
        {
            dist_coeffs_cv = Mat::zeros(8, 1, CV_64F);
            for (int i = 0; i < 8; ++i)
                dist_coeffs_cv.at<double>(i, 0) = dist_coeffs_8(i);
        }
        else
        {
            dist_coeffs_cv = Mat::zeros(5, 1, CV_64F);
            for (int i = 0; i < 5; ++i)
                dist_coeffs_cv.at<double>(i, 0) = dist_coeffs_5(i);
        }
    }

    // 设置使用OpenCV接口还是自定义公式
    void setOpenCVDistortion(bool use_opencv)
    {
        this->use_opencv_distortion = use_opencv;
        // cout << "畸变计算方式切换为: " << (use_opencv ? "OpenCV::projectPoints 接口" : "自定义公式") << endl;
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

    /**
     * @brief 根据强度值获取颜色 (蓝->绿->黄->红)
     * OpenCV使用BGR颜色顺序：Vec3b(Blue, Green, Red)
     * @param intensity 反射强度值 (0-255)
     * @return Vec3b 对应的BGR颜色
     */
    Vec3b getColorFromIntensity(float intensity)
    {
        // 确保强度值在 [0, 255] 范围内
        int intensity_val = static_cast<int>(intensity);
        intensity_val = max(0, min(255, intensity_val));
        Vec3b color;

        // 将 0-255 范围划分为 3 段，每段 85
        // 阶段1: 0   - 84   (蓝 -> 绿)
        // 阶段2: 85  - 169  (绿 -> 黄)
        // 阶段3: 170 - 255  (黄 -> 红)

        if (intensity_val < 85)
        {
            // 蓝 (B=255, G=0, R=0) -> 绿 (B=0, G=255, R=0)
            // 蓝色(B) 逐渐下降, 绿色(G) 逐渐上升
            // 蓝色: 255 -> 0
            // 绿色: 0 -> 255

            int g_val = intensity_val * 3; // G从0加速到255
            int b_val = 255 - g_val;       // B从255下降到0

            color = Vec3b(max(0, b_val), min(255, g_val), 0);
        }
        else if (intensity_val < 170)
        {
            // 绿 (B=0, G=255, R=0) -> 黄 (B=0, G=255, R=255)
            // 红色(R) 逐渐上升, 绿色(G) 保持不变

            int r_val = (intensity_val - 85) * 3; // R从0加速到255

            color = Vec3b(0, 255, min(255, r_val));
        }
        else
        {
            // 黄 (B=0, G=255, R=255) -> 红 (B=0, G=0, R=255)
            // 绿色(G) 逐渐下降, 红色(R) 保持不变

            int g_val = 255 - (intensity_val - 170) * 3; // G从255下降到0

            color = Vec3b(0, max(0, g_val), 255);
        }

        // 由于我们使用了 *3 的加速因子 (85*3 ≈ 255)，确保值不会溢出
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
     * @brief 应用自定义畸变校正（支持5参数和8参数）
     * @param x 归一化相机坐标x
     * @param y 归一化相机坐标y
     * @param x_distorted 输出畸变后坐标x
     * @param y_distorted 输出畸变后坐标y
     */
    void applyDistortion_Custom(double x, double y, double &x_distorted, double &y_distorted)
    {
        double r2 = x * x + y * y;
        double r4 = r2 * r2;
        double r6 = r4 * r2;

        const VectorXd &dist_coeffs = use_8_params ? dist_coeffs_8 : dist_coeffs_5;

        // 径向畸变部分
        double radial_dist;

        if (use_8_params)
        {
            // 有理函数模型（根据用户反馈，比多项式模型更准确）
            // 参数顺序: [k1, k2, p1, p2, k3, k4, k5, k6]
            // k1=dist_coeffs(0), k2=dist_coeffs(1), k3=dist_coeffs(4)
            // k4=dist_coeffs(5), k5=dist_coeffs(6), k6=dist_coeffs(7)

            // numerator: 1 + k1*r^2 + k2*r^4 + k3*r^6
            double numerator = 1.0 + dist_coeffs(0) * r2 + dist_coeffs(1) * r4 + dist_coeffs(4) * r6;
            // denominator: 1 + k4*r^2 + k5*r^4 + k6*r^6
            double denominator = 1.0 + dist_coeffs(5) * r2 + dist_coeffs(6) * r4 + dist_coeffs(7) * r6;
            radial_dist = numerator / denominator;
        }
        else
        {
            // 5参数畸变模型（经典布朗模型）
            // k1, k2, p1, p2, k3
            radial_dist = 1.0 + dist_coeffs(0) * r2 + dist_coeffs(1) * r4 + dist_coeffs(4) * r6;
        }

        double x_rad = x * radial_dist;
        double y_rad = y * radial_dist;

        // 切向畸变 (p1, p2)
        // p1=dist_coeffs(2), p2=dist_coeffs(3)
        x_distorted = x_rad + 2 * dist_coeffs(2) * x * y + dist_coeffs(3) * (r2 + 2 * x * x);
        y_distorted = y_rad + dist_coeffs(2) * (r2 + 2 * y * y) + 2 * dist_coeffs(3) * x * y;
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

        // ----------------------------------------------------
        // A. 使用 OpenCV::projectPoints 接口进行投影和畸变校正
        // ----------------------------------------------------
        if (use_opencv_distortion)
        {
            // 1. 准备3D点数据 (OpenCV要求 Mat 格式，N x 3 或 1 x N x 3)
            vector<Point3f> object_points_cv;
            vector<float> intensities;
            vector<float> depths; // 用于基于深度的绘制

            for (const auto &point : *cloud)
            {
                Vector3d pt_world(point.x, point.y, point.z);

                // 转换到相机坐标系 P_C = T_C_W * P_W
                Vector3d pt_camera = T_camera_world * pt_world;

                if (pt_camera(2) > 0.1) // Zc > 0.1 (在相机前方)
                {
                    object_points_cv.emplace_back(Point3f(pt_camera(0), pt_camera(1), pt_camera(2)));
                    intensities.push_back(point.intensity);
                    depths.push_back(pt_camera(2));
                }
            }

            if (object_points_cv.empty())
                return;

            // 2. 准备参数
            Mat R_id = Mat::eye(3, 3, CV_64F);     // 旋转矩阵 (P_C 到 P_C)
            Mat t_zero = Mat::zeros(3, 1, CV_64F); // 平移向量 (P_C 到 P_C)

            cv::Vec3d rvec(0, 0, 0); // 零旋转
            cv::Vec3d tvec(0, 0, 0); // 零平移

            vector<Point2f> image_points;

            // 3. 调用 OpenCV::projectPoints
            // 该函数会同时完成畸变和内参投影

            cv::projectPoints(object_points_cv, rvec, tvec, K_cv, dist_coeffs_cv, image_points);

            // 4. 绘制点
            for (size_t i = 0; i < image_points.size(); ++i)
            {
                Point2f pt = image_points[i];
                if (pt.x >= 0 && pt.x < image.cols && pt.y >= 0 && pt.y < image.rows)
                {
                    Vec3b color = getColorFromIntensity(intensities[i]);

                    // 使用深度进行半径缩放
                    int radius = max(2, static_cast<int>(2.0 / depths[i]));
                    cv::circle(image, pt, radius,
                               Scalar(color[0], color[1], color[2]), -1);
                }
            }
        }
        // ----------------------------------------------------
        // B. 使用自定义公式进行投影和畸变校正
        // ----------------------------------------------------
        else
        {
            for (const auto &point : *cloud)
            {
                // 假设点在World坐标系 (P_W)
                Vector3d pt_world(point.x, point.y, point.z);

                // 转换到相机坐标系 P_C = T_C_W * P_W
                Vector3d pt_camera = T_camera_world * pt_world;
                double depth = pt_camera(2);

                // 检查点是否在相机前方 (Zc > 0.1)
                if (depth <= 0.1)
                    continue;

                // 归一化相机坐标
                double x = pt_camera(0) / depth;
                double y = pt_camera(1) / depth;

                const double MAX_NORM_COORD = 1.2;
                if (std::abs(x) > MAX_NORM_COORD || std::abs(y) > MAX_NORM_COORD)
                    continue;

                // 应用自定义畸变公式
                double x_distorted, y_distorted;
                applyDistortion_Custom(x, y, x_distorted, y_distorted);

                // 像素坐标
                double u = K(0, 0) * x_distorted + K(0, 2);
                double v = K(1, 1) * y_distorted + K(1, 2);

                // 检查点是否在图像范围内
                if (u >= 0 && u < image.cols - 1 && v >= 0 && v < image.rows - 1)
                {
                    Vec3b color = getColorFromIntensity(point.intensity);

                    // 基于深度的半径缩放
                    int radius = max(2, static_cast<int>(2.0 / depth));
                    cv::circle(image, Point2i(u, v), radius,
                               Scalar(color[0], color[1], color[2]), -1);
                }
            }
        }
    }

    // 滑窗投影主逻辑
    void processAll()
    {
        cout << "=========================================" << endl;
        cout << "开始处理LiDAR到图像的投影 (滑窗叠加模式)" << endl;
        cout << "畸变模型: " << (use_8_params ? "8参数" : "5参数") << endl;
        cout << "畸变计算方式: " << (use_opencv_distortion ? "OpenCV::projectPoints" : "自定义公式") << endl;
        cout << "图像文件夹: " << img_folder << endl;
        cout << "点云文件夹: " << pcd_folder << endl;
        cout << "输出文件夹: " << output_folder << endl;
        cout << "=========================================" << endl;

        // 1. 文件加载和排序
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
                 << " | 投影点云范围: " << pcd_start_idx + 1 << " - " << pcd_end_idx << " 帧"
                 << " | 畸变计算: " << (use_opencv_distortion ? "OpenCV" : "自定义")
                 << " | 模型: " << (use_8_params ? "8参数" : "5参数") << endl;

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
            string output_filename = output_ss.str() + (use_opencv_distortion ? "_ocv" : "_custom") +
                                     (use_8_params ? "_8p" : "_5p") + "_projected.png";
            string output_path = output_folder + "/" + output_filename;
            imwrite(output_path, projected_image);
            output_path = output_folder + "/" + output_ss.str() + ".png";
            imwrite(output_path, image.clone());

            processed_count++;
            // cout << "Saved: " << output_path << endl;
        }

        cout << "\n=========================================" << endl;
        cout << "处理完成!" << endl;
        cout << "成功处理 " << processed_count << " 帧." << endl;
        cout << "使用的畸变模型: " << (use_8_params ? "8参数" : "5参数") << endl;
        cout << "使用的计算方式: " << (use_opencv_distortion ? "OpenCV" : "自定义") << endl;
        cout << "=========================================" << endl;
    }

    // 主执行函数
    void run()
    {
        cout << "LiDAR到图像投影器启动..." << endl;
        cout << "初始化畸变模型: " << (use_8_params ? "8参数" : "5参数") << endl;
        cout << "初始化计算方式: " << (use_opencv_distortion ? "OpenCV" : "自定义公式") << endl;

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
    // 默认设置
    bool use_8_params = true;
    bool use_opencv_distortion = true; // 默认使用自定义公式

    // 命令行参数解析
    if (argc > 1)
    {
        for (int i = 1; i < argc; ++i)
        {
            string arg = argv[i];
            if (arg == "--5params" || arg == "-5")
            {
                use_8_params = false;
            }
            else if (arg == "--8params" || arg == "-8")
            {
                use_8_params = true;
            }
            else if (arg == "--opencv" || arg == "-ocv")
            {
                use_opencv_distortion = true;
            }
            else if (arg == "--custom" || arg == "-c")
            {
                use_opencv_distortion = false;
            }
        }
    }

    // 创建投影器并运行
    LidarToImageProjector projector(use_8_params, use_opencv_distortion);
    projector.run();

    return 0;
}