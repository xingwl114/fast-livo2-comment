cmake_minimum_required(VERSION 3.0.2)
project(dataset_to_rosbag)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找依赖包
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rosbag
  sensor_msgs
  cv_bridge
  pcl_ros
  pcl_conversions
)

find_package(OpenCV REQUIRED)
find_package(PCL 1.10 REQUIRED)
find_package(Boost REQUIRED filesystem system)
find_package(Eigen3 REQUIRED)

# 包含目录
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${Eigen3_INCLUDE_DIRS}
)

# 创建可执行文件
add_executable(dataset_to_rosbag dataset_to_rosbag.cpp point_xyzit.h)
add_executable(dynamic_projection dynamic_projection_d8_cv_new.cpp)


# 链接库
target_link_libraries(dataset_to_rosbag
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${PCL_LIBRARIES}
  ${Boost_LIBRARIES}
)

# 链接库 - dynamic_projection
target_link_libraries(dynamic_projection
  ${catkin_LIBRARIES}
  ${OpenCV_LIBS}
  ${PCL_LIBRARIES}
  ${Boost_LIBRARIES}
  ${Boost_FILESYSTEM_LIBRARY}
  ${Boost_SYSTEM_LIBRARY}
)

# 安装目标
install(TARGETS dataset_to_rosbag dynamic_projection
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)