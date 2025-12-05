#include <ros/ros.h>
#include <rosbag/bag.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl_conversions/pcl_conversions.h>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <boost/filesystem.hpp>
#include <boost/progress.hpp>

#include "point_xyzit.h" // 包含自定义点类型

namespace fs = boost::filesystem;

// ================= 配置参数 =================
struct Config
{
    std::string dataset_path = "/data/20251111_145935_01";
    std::string output_bag_path = "/data/20251111_145935_01/20251111_145935.bag";

    std::string imu_txt = "imu.txt";
    std::string image_txt = "image.txt";
    std::string pcd_txt = "pcd.txt";

    std::string image_folder = "img";
    std::string pcd_folder = "pcd";

    std::string topic_imu = "/drivers/imu";
    std::string topic_img = "/drivers/camera/frontmain";
    std::string topic_lidar = "/drivers/lidar/top";

    std::string frame_id_imu = "body";
    std::string frame_id_img = "camera_init";
    std::string frame_id_lidar = "lidar";

    double acc_scale = 1.0;
    double gyr_scale = 1.0;

    // 点云处理参数
    int point_filter_num = 1; // 点云降采样因子

    // 时间戳处理选项
    bool use_absolute_timestamp = true; // 是否计算绝对时间戳
};

class DatasetToRosbagConverter
{
private:
    Config config_;
    rosbag::Bag bag_;

public:
    DatasetToRosbagConverter(const Config &config) : config_(config) {}

    ~DatasetToRosbagConverter()
    {
        if (bag_.isOpen())
        {
            bag_.close();
            std::cout << "Rosbag 文件已关闭" << std::endl;
        }
    }

    bool initialize()
    {
        try
        {
            fs::path output_path(config_.output_bag_path);
            fs::create_directories(output_path.parent_path());

            bag_.open(config_.output_bag_path, rosbag::bagmode::Write);
            std::cout << "输出 Bag 路径: " << config_.output_bag_path << std::endl;
            return true;
        }
        catch (const rosbag::BagException &e)
        {
            std::cerr << "打开 rosbag 失败: " << e.what() << std::endl;
            return false;
        }
    }

    double getTimestampFromFilename(const std::string &filename)
    {
        try
        {
            fs::path path(filename);
            std::string stem = path.stem().string(); // 已经去掉了扩展名

            // 直接转换整个 stem
            return std::stod(stem);
        }
        catch (const std::exception &e)
        {
            std::cerr << "错误: 无法从文件名 " << filename << " 解析时间戳: " << e.what() << std::endl;
            return -1.0;
        }
    }

    // 处理 IMU 数据
    bool processImu()
    {
        // 修正：使用 .string() 方法将 path 转换为 string
        std::string imu_path = (fs::path(config_.dataset_path) / config_.imu_txt).string();

        if (!fs::exists(imu_path))
        {
            std::cerr << "错误: 找不到 " << imu_path << std::endl;
            return false;
        }

        std::cout << "正在处理 IMU 数据..." << std::endl;

        std::ifstream file(imu_path);
        std::string line;
        size_t processed = 0;

        boost::progress_display progress(100, std::cout, "IMU 进度: ");

        while (std::getline(file, line))
        {
            if (line.empty() || line[0] == '#')
                continue;

            std::istringstream iss(line);
            double time, ax, ay, az, gx, gy, gz;

            if (!(iss >> time >> ax >> ay >> az >> gx >> gy >> gz))
            {
                std::cerr << "警告: 解析 IMU 行失败: " << line << std::endl;
                continue;
            }

            sensor_msgs::Imu imu_msg;
            imu_msg.header.stamp = ros::Time(time);
            imu_msg.header.frame_id = config_.frame_id_imu;

            imu_msg.linear_acceleration.x = ax * config_.acc_scale;
            imu_msg.linear_acceleration.y = ay * config_.acc_scale;
            imu_msg.linear_acceleration.z = az * config_.acc_scale;

            imu_msg.angular_velocity.x = gx * config_.gyr_scale;
            imu_msg.angular_velocity.y = gy * config_.gyr_scale;
            imu_msg.angular_velocity.z = gz * config_.gyr_scale;

            imu_msg.orientation.w = 1.0;

            bag_.write(config_.topic_imu, imu_msg.header.stamp, imu_msg);

            ++progress;
            processed++;
        }

        std::cout << "IMU 处理完成，共处理 " << processed << " 条数据" << std::endl;
        return processed > 0;
    }

    // 处理图像数据
    bool processImages()
    {
        // 修正：使用 .string() 方法将 path 转换为 string
        std::string image_list_path = (fs::path(config_.dataset_path) / config_.image_txt).string();

        if (!fs::exists(image_list_path))
        {
            std::cerr << "错误: 找不到 " << image_list_path << std::endl;
            return false;
        }

        std::cout << "正在处理图像数据..." << std::endl;

        std::ifstream file(image_list_path);
        std::string filename;
        std::vector<std::string> file_list;

        while (std::getline(file, filename))
        {
            filename.erase(0, filename.find_first_not_of(" \t\r\n"));
            filename.erase(filename.find_last_not_of(" \t\r\n") + 1);
            if (!filename.empty())
            {
                file_list.push_back(filename);
            }
        }

        if (file_list.empty())
        {
            std::cout << "警告: 图像列表为空" << std::endl;
            return false;
        }

        boost::progress_display progress(file_list.size(), std::cout, "图像进度: ");
        size_t processed = 0;

        for (const auto &fname : file_list)
        {
            double timestamp = getTimestampFromFilename(fname);
            std::cout << "timestamp: " << std::to_string(timestamp) << '\n';
            if (timestamp < 0)
            {
                ++progress;
                continue;
            }

            // 修正：使用 .string() 方法将 path 转换为 string
            std::string image_path = (fs::path(config_.dataset_path) / config_.image_folder / fname).string();

            if (!fs::exists(image_path))
            {
                std::cerr << "警告: 图片缺失 " << image_path << std::endl;
                ++progress;
                continue;
            }

            cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
            if (image.empty())
            {
                std::cerr << "警告: 无法读取图片 " << image_path << std::endl;
                ++progress;
                continue;
            }

            std_msgs::Header header;
            header.stamp = ros::Time(timestamp);
            header.frame_id = config_.frame_id_img;

            cv_bridge::CvImage cv_image(header, "bgr8", image);
            sensor_msgs::ImagePtr img_msg = cv_image.toImageMsg();

            bag_.write(config_.topic_img, img_msg->header.stamp, img_msg);

            ++progress;
            processed++;
        }

        std::cout << "图像处理完成，共处理 " << processed << "/" << file_list.size() << " 张图像" << std::endl;
        return processed > 0;
    }

    // 处理点云数据（使用自定义 PointXYZIT）
    bool processPointClouds()
    {
        // 修正：使用 .string() 方法将 path 转换为 string
        std::string pcd_list_path = (fs::path(config_.dataset_path) / config_.pcd_txt).string();

        if (!fs::exists(pcd_list_path))
        {
            std::cerr << "错误: 找不到 " << pcd_list_path << std::endl;
            return false;
        }

        std::cout << "正在处理点云数据（使用 PointXYZIT）..." << std::endl;

        std::ifstream file(pcd_list_path);
        std::string filename;
        std::vector<std::string> file_list;

        while (std::getline(file, filename))
        {
            filename.erase(0, filename.find_first_not_of(" \t\r\n"));
            filename.erase(filename.find_last_not_of(" \t\r\n") + 1);
            if (!filename.empty())
            {
                file_list.push_back(filename);
            }
        }

        if (file_list.empty())
        {
            std::cout << "警告: 点云列表为空" << std::endl;
            return false;
        }

        boost::progress_display progress(file_list.size(), std::cout, "点云进度: ");
        size_t processed = 0;

        for (const auto &fname : file_list)
        {
            double base_timestamp = getTimestampFromFilename(fname);
            if (base_timestamp < 0)
            {
                ++progress;
                continue;
            }

            // 修正：使用 .string() 方法将 path 转换为 string
            std::string pcd_path = (fs::path(config_.dataset_path) / config_.pcd_folder / fname).string();

            if (!fs::exists(pcd_path))
            {
                std::cerr << "警告: PCD 文件缺失 " << pcd_path << std::endl;
                ++progress;
                continue;
            }

            try
            {
                // 使用自定义的 PointXYZIT 类型读取 PCD 文件
                pcl::PointCloud<pcl::PointXYZIT>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZIT>);

                if (pcl::io::loadPCDFile<pcl::PointXYZIT>(pcd_path, *cloud) == -1)
                {
                    std::cerr << "警告: 无法以 PointXYZIT 格式读取 PCD 文件 " << pcd_path << std::endl;

                    // 尝试使用通用格式读取
                    pcl::PCLPointCloud2 cloud2;
                    if (pcl::io::loadPCDFile(pcd_path, cloud2) == -1)
                    {
                        std::cerr << "错误: 无法读取 PCD 文件 " << pcd_path << std::endl;
                        ++progress;
                        continue;
                    }

                    // 转换为 PointCloud<pcl::PointXYZIT>
                    pcl::fromPCLPointCloud2(cloud2, *cloud);
                }

                // 计算每个点的绝对时间戳（如果需要）
                if (config_.use_absolute_timestamp)
                {
                    // 遍历点云，为每个点计算绝对时间戳
                    // 注意：这里我们假设 dt 字段存储的是相对于第一个点的时间差（秒）
                    for (auto &point : cloud->points)
                    {
                        // point.dt 已经是相对于第一个点的时间差
                        // 第一个点的绝对时间戳 = base_timestamp
                        // 其他点的绝对时间戳 = base_timestamp + point.dt
                        // 但通常我们只需要保留 dt 字段，FAST-LIVO2 会自己计算
                        // 所以这里我们不做修改，保持原始 dt 值
                    }
                }

                // 对点云进行降采样
                if (config_.point_filter_num > 1)
                {
                    pcl::PointCloud<pcl::PointXYZIT>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZIT>);
                    for (size_t i = 0; i < cloud->size(); i++)
                    {
                        if (i % config_.point_filter_num == 0)
                        {
                            filtered_cloud->push_back((*cloud)[i]);
                        }
                    }
                    cloud = filtered_cloud;
                }

                // 打印第一个点信息用于调试
                if (processed == 0 && !cloud->empty())
                {
                    const auto &first_point = cloud->points[10000];
                    std::cout << "第一个点信息: "
                              << "x=" << first_point.x
                              << ", y=" << first_point.y
                              << ", z=" << first_point.z
                              << ", intensity=" << first_point.intensity
                              << ", dt=" << first_point.dt << std::endl;
                }

                // 转换为 ROS 消息
                sensor_msgs::PointCloud2 pc2_msg;
                pcl::toROSMsg(*cloud, pc2_msg);
                pc2_msg.header.stamp = ros::Time(base_timestamp);
                pc2_msg.header.frame_id = config_.frame_id_lidar;

                // 打印点云消息的字段信息
                if (processed == 0)
                {
                    std::cout << "点云字段: ";
                    for (const auto &field : pc2_msg.fields)
                    {
                        std::cout << field.name << " ";
                    }
                    std::cout << std::endl;
                    std::cout << "点云大小: " << cloud->size() << " 个点" << std::endl;
                }

                bag_.write(config_.topic_lidar, pc2_msg.header.stamp, pc2_msg);

                ++progress;
                processed++;
            }
            catch (const std::exception &e)
            {
                std::cerr << "处理 PCD " << fname << " 失败: " << e.what() << std::endl;
                ++progress;
            }
        }

        std::cout << "点云处理完成，共处理 " << processed << "/" << file_list.size() << " 个点云" << std::endl;
        return processed > 0;
    }

    void run()
    {
        if (!initialize())
        {
            std::cerr << "初始化失败，程序退出" << std::endl;
            return;
        }

        auto start_time = std::chrono::steady_clock::now();

        std::cout << "\n开始转换数据集..." << std::endl;

        // 处理 IMU 数据
        std::cout << "\n=== 处理 IMU 数据 ===" << std::endl;
        if (!processImu())
        {
            std::cerr << "IMU 数据处理失败或没有数据" << std::endl;
        }

        // 处理图像数据
        std::cout << "\n=== 处理图像数据 ===" << std::endl;
        if (!processImages())
        {
            std::cerr << "图像数据处理失败或没有数据" << std::endl;
        }

        // 处理点云数据
        std::cout << "\n=== 处理点云数据 ===" << std::endl;
        if (!processPointClouds())
        {
            std::cerr << "点云数据处理失败或没有数据" << std::endl;
        }

        auto end_time = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::seconds>(end_time - start_time);

        std::cout << "\n================================" << std::endl;
        std::cout << "转换完成！" << std::endl;
        std::cout << "总耗时: " << duration.count() << " 秒" << std::endl;
        std::cout << "输出文件: " << config_.output_bag_path << std::endl;
        std::cout << "请使用以下命令检查结果:" << std::endl;
        std::cout << "  rosbag info " << config_.output_bag_path << std::endl;
        std::cout << "  rosbag play " << config_.output_bag_path << std::endl;
        std::cout << "================================" << std::endl;
    }
};

int main(int argc, char **argv)
{
    // 初始化 ROS（仅用于时间戳，不创建节点）
    ros::Time::init();

    Config config;

    // 从命令行参数读取配置
    if (argc > 1)
    {
        config.dataset_path = argv[1];
        if (argc > 2)
        {
            config.output_bag_path = argv[2];
        }
        else
        {
            config.output_bag_path = config.dataset_path + "/output.bag";
        }
    }
    else
    {
        std::cout << "使用方法: " << std::endl;
        std::cout << "  " << argv[0] << " <数据集路径> [输出文件路径]" << std::endl;
        std::cout << "示例: " << std::endl;
        std::cout << "  " << argv[0] << " /home/user/dataset /home/user/output.bag" << std::endl;
    }

    // 检查数据集路径是否存在
    if (!fs::exists(config.dataset_path))
    {
        std::cerr << "错误: 数据集路径不存在: " << config.dataset_path << std::endl;
        return 1;
    }

    std::cout << "数据集路径: " << config.dataset_path << std::endl;
    std::cout << "输出文件: " << config.output_bag_path << std::endl;

    DatasetToRosbagConverter converter(config);
    converter.run();

    return 0;
}