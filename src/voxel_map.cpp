/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "voxel_map.h"

void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc, Eigen::Matrix3d &cov)
{
  if (pb[2] == 0)
    pb[2] = 0.0001;                                                  // 防止除以0
  float range = sqrt(pb[0] * pb[0] + pb[1] * pb[1] + pb[2] * pb[2]); // 计算距离
  float range_var = range_inc * range_inc;                           // 测距方差
  Eigen::Matrix2d direction_var;
  direction_var << pow(sin(DEG2RAD(degree_inc)), 2), 0, 0, pow(sin(DEG2RAD(degree_inc)), 2); // 构建了一个 2x2 的对角矩阵，表示角度误差
  Eigen::Vector3d direction(pb);
  direction.normalize(); // 测距方向单位向量
  Eigen::Matrix3d direction_hat;
  direction_hat << 0, -direction(2), direction(1), direction(2), 0, -direction(0), -direction(1), direction(0), 0; // 构建反对称矩阵
  Eigen::Vector3d base_vector1(1, 1, -(direction(0) + direction(1)) / direction(2));                               // 与测距方向垂直的向量
  base_vector1.normalize();                                                                                        // 单位化
  Eigen::Vector3d base_vector2 = base_vector1.cross(direction);                                                    // 叉乘得到与测距方向和v1垂直的向量v2
  base_vector2.normalize();                                                                                        // 单位化
  Eigen::Matrix<double, 3, 2> N;
  N << base_vector1(0), base_vector2(0), base_vector1(1), base_vector2(1), base_vector1(2), base_vector2(2); // v1v2构成测距方向的切平面
  Eigen::Matrix<double, 3, 2> A = range * direction_hat * N;                                                 // 得到range*[v2 -v1]
  cov = direction * range_var * direction.transpose() + A * direction_var * A.transpose();                   // 径向方差+切向方差
}

void loadVoxelConfig(ros::NodeHandle &nh, VoxelMapConfig &voxel_config)
{
  nh.param<bool>("publish/pub_plane_en", voxel_config.is_pub_plane_map_, false);

  nh.param<int>("lio/max_layer", voxel_config.max_layer_, 1);
  nh.param<double>("lio/voxel_size", voxel_config.max_voxel_size_, 0.5);
  nh.param<double>("lio/min_eigen_value", voxel_config.planner_threshold_, 0.01);
  nh.param<double>("lio/sigma_num", voxel_config.sigma_num_, 3);
  nh.param<double>("lio/beam_err", voxel_config.beam_err_, 0.02);
  nh.param<double>("lio/dept_err", voxel_config.dept_err_, 0.05);
  nh.param<vector<int>>("lio/layer_init_num", voxel_config.layer_init_num_, vector<int>{5, 5, 5, 5, 5});
  nh.param<int>("lio/max_points_num", voxel_config.max_points_num_, 50);
  nh.param<int>("lio/max_iterations", voxel_config.max_iterations_, 5);

  nh.param<bool>("local_map/map_sliding_en", voxel_config.map_sliding_en, false);
  nh.param<int>("local_map/half_map_size", voxel_config.half_map_size, 100);
  nh.param<double>("local_map/sliding_thresh", voxel_config.sliding_thresh, 8);
}

void VoxelOctoTree::init_plane(const std::vector<pointWithVar> &points, std::shared_ptr<VoxelPlane> plane)
{
  plane->plane_var_ = Eigen::Matrix<double, 6, 6>::Zero();
  plane->covariance_ = Eigen::Matrix3d::Zero();
  plane->center_ = Eigen::Vector3d::Zero();
  plane->normal_ = Eigen::Vector3d::Zero();
  plane->points_size_ = points.size();
  plane->radius_ = 0;
  // 1. 计算点云的均值与协方差矩阵
  for (auto pv : points)
  {
    plane->covariance_ += pv.point_w * pv.point_w.transpose();
    plane->center_ += pv.point_w;
  }
  plane->center_ = plane->center_ / plane->points_size_;
  plane->covariance_ = plane->covariance_ / plane->points_size_ - plane->center_ * plane->center_.transpose();
  // 2. 特征值分解
  Eigen::EigenSolver<Eigen::Matrix3d> es(plane->covariance_);
  Eigen::Matrix3cd evecs = es.eigenvectors();
  Eigen::Vector3cd evals = es.eigenvalues();
  Eigen::Vector3d evalsReal;
  evalsReal = evals.real();
  Eigen::Matrix3f::Index evalsMin, evalsMax;
  evalsReal.rowwise().sum().minCoeff(&evalsMin);
  evalsReal.rowwise().sum().maxCoeff(&evalsMax);
  int evalsMid = 3 - evalsMin - evalsMax;
  Eigen::Vector3d evecMin = evecs.real().col(evalsMin);
  Eigen::Vector3d evecMid = evecs.real().col(evalsMid);
  Eigen::Vector3d evecMax = evecs.real().col(evalsMax);
  Eigen::Matrix3d J_Q;
  J_Q << 1.0 / plane->points_size_, 0, 0, 0, 1.0 / plane->points_size_, 0, 0, 0, 1.0 / plane->points_size_;
  // && evalsReal(evalsMid) > 0.05
  //&& evalsReal(evalsMid) > 0.01
  // 3. 平面判定:最小特征值小于阈值
  if (evalsReal(evalsMin) < planer_threshold_)
  {
    // 平面参数的不确定性传播:
    //(1)每个输入点都有测量误差 points[i].var。
    //(2)平面参数是由这些点算出来的，所以点的误差会传导给平面参数。
    //(3)代码利用特征值分解的扰动理论，推导出一阶导数J，计算出：“如果输入点抖动一点点，拟合出的法向量和中心点会抖动多少”。
    for (int i = 0; i < points.size(); i++)
    {
      Eigen::Matrix<double, 6, 3> J;
      Eigen::Matrix3d F;
      for (int m = 0; m < 3; m++)
      {
        if (m != (int)evalsMin)
        {
          Eigen::Matrix<double, 1, 3> F_m =
              (points[i].point_w - plane->center_).transpose() / ((plane->points_size_) * (evalsReal[evalsMin] - evalsReal[m])) *
              (evecs.real().col(m) * evecs.real().col(evalsMin).transpose() + evecs.real().col(evalsMin) * evecs.real().col(m).transpose());
          F.row(m) = F_m;
        }
        else
        {
          Eigen::Matrix<double, 1, 3> F_m;
          F_m << 0, 0, 0;
          F.row(m) = F_m;
        }
      }
      J.block<3, 3>(0, 0) = evecs.real() * F;
      J.block<3, 3>(3, 0) = J_Q;
      plane->plane_var_ += J * points[i].var * J.transpose(); // 累加得到平面参数的协方差矩阵
    }
    // 5. 提取并保存几何参数
    plane->normal_ << evecs.real()(0, evalsMin), evecs.real()(1, evalsMin), evecs.real()(2, evalsMin);
    plane->y_normal_ << evecs.real()(0, evalsMid), evecs.real()(1, evalsMid), evecs.real()(2, evalsMid);
    plane->x_normal_ << evecs.real()(0, evalsMax), evecs.real()(1, evalsMax), evecs.real()(2, evalsMax);
    plane->min_eigen_value_ = evalsReal(evalsMin);
    plane->mid_eigen_value_ = evalsReal(evalsMid);
    plane->max_eigen_value_ = evalsReal(evalsMax);
    plane->radius_ = sqrt(evalsReal(evalsMax));
    plane->d_ = -(plane->normal_(0) * plane->center_(0) + plane->normal_(1) * plane->center_(1) + plane->normal_(2) * plane->center_(2));
    plane->is_plane_ = true;
    plane->is_update_ = true;
    if (!plane->is_init_)
    {
      plane->id_ = voxel_plane_id;
      voxel_plane_id++;
      plane->is_init_ = true;
    }
  }
  else
  {
    plane->is_update_ = true;
    plane->is_plane_ = false;
  }
}

void VoxelOctoTree::init_octo_tree()
{
  // 要积累足够的点
  if (temp_points_.size() > points_size_threshold_)
  {
    // 初始化平面参数
    init_plane(temp_points_, plane_ptr_);
    if (plane_ptr_->is_plane_ == true)
    {
      octo_state_ = 0;
      // new added
      if (temp_points_.size() > max_points_num_)
      {
        update_enable_ = false;                         // 锁定节点
        std::vector<pointWithVar>().swap(temp_points_); // 释放内存
        new_points_ = 0;
      }
    }
    else
    {
      octo_state_ = 1; // 状态 1 表示这是中间节点（Branch）
      cut_octo_tree(); // 分裂octree
    }
    init_octo_ = true;
    new_points_ = 0;
  }
}

// void VoxelOctoTree::cut_octo_tree()
// {
//   // 递归终止条件
//   if (layer_ >= max_layer_)
//   {
//     octo_state_ = 0;
//     return;
//   }
//   for (size_t i = 0; i < temp_points_.size(); i++)
//   {
//     int xyz[3] = {0, 0, 0};
//     // 判断点在中心点的哪个方位
//     if (temp_points_[i].point_w[0] > voxel_center_[0])
//     {
//       xyz[0] = 1;
//     }
//     if (temp_points_[i].point_w[1] > voxel_center_[1])
//     {
//       xyz[1] = 1;
//     }
//     if (temp_points_[i].point_w[2] > voxel_center_[2])
//     {
//       xyz[2] = 1;
//     }
//     // 计算子节点索引
//     int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
//     // 如果该方位的子节点还不存在，就创建一个新的
//     if (leaves_[leafnum] == nullptr)
//     {
//       leaves_[leafnum] = std::make_shared<VoxelOctoTree>(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_, planer_threshold_);
//       leaves_[leafnum]->layer_init_num_ = layer_init_num_;
//       leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
//       leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
//       leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
//       leaves_[leafnum]->quater_length_ = quater_length_ / 2;
//     }
//     leaves_[leafnum]->temp_points_.push_back(temp_points_[i]);
//     leaves_[leafnum]->new_points_++;
//   }
//   // 递归处理子节点
//   for (uint i = 0; i < 8; i++)
//   {
//     if (leaves_[i] != nullptr)
//     {
//       // 懒惰检查：只有子节点的点数足够多才处理
//       if (leaves_[i]->temp_points_.size() > leaves_[i]->points_size_threshold_)
//       {
//         // 1. 尝试拟合平面
//         init_plane(leaves_[i]->temp_points_, leaves_[i]->plane_ptr_);
//         // 2. 判断结果
//         if (leaves_[i]->plane_ptr_->is_plane_)
//         {
//           // 喜大普奔：子节点成功拟合成平面,标记为叶子
//           leaves_[i]->octo_state_ = 0;
//           // 如果点太多，锁定并清空内存（内存优化）
//           if (leaves_[i]->temp_points_.size() > leaves_[i]->max_points_num_)
//           {
//             leaves_[i]->update_enable_ = false;
//             std::vector<pointWithVar>().swap(leaves_[i]->temp_points_);
//             new_points_ = 0;
//           }
//         }
//         else
//         {
//           // 悲剧：子节点依然很乱，不是平面
//           leaves_[i]->octo_state_ = 1; // 标记为中间节点
//           // 递归：子节点再次调用 cut_octo_tree，继续切分！
//           leaves_[i]->cut_octo_tree();
//         }
//         // 标记子节点已初始化
//         leaves_[i]->init_octo_ = true;
//         leaves_[i]->new_points_ = 0;
//       }
//     }
//   }
// }

void VoxelOctoTree::cut_octo_tree()
{
  // 递归终止条件
  if (layer_ >= max_layer_)
  {
    octo_state_ = 0;
    return;
  }

  // 1. 将点分发给子节点
  for (size_t i = 0; i < temp_points_.size(); i++)
  {
    int xyz[3] = {0, 0, 0};
    // 判断点在中心点的哪个方位
    if (temp_points_[i].point_w[0] > voxel_center_[0])
    {
      xyz[0] = 1;
    }
    if (temp_points_[i].point_w[1] > voxel_center_[1])
    {
      xyz[1] = 1;
    }
    if (temp_points_[i].point_w[2] > voxel_center_[2])
    {
      xyz[2] = 1;
    }

    // 计算子节点索引
    int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];

    // 如果该方位的子节点还不存在，就创建一个新的
    if (leaves_[leafnum] == nullptr)
    {
      // 这里的 std::make_shared 是正确的
      leaves_[leafnum] = std::make_shared<VoxelOctoTree>(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_, planer_threshold_);
      leaves_[leafnum]->layer_init_num_ = layer_init_num_;
      leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
      leaves_[leafnum]->quater_length_ = quater_length_ / 2;
    }
    leaves_[leafnum]->temp_points_.push_back(temp_points_[i]);
    leaves_[leafnum]->new_points_++;
  }

  // ==========================================================
  // 【关键修复】：分发完成后，强制释放当前节点的点云内存！
  // ==========================================================
  std::vector<pointWithVar>().swap(temp_points_);
  // temp_points_.clear(); // clear() 不一定释放容量，swap() 是最彻底的释放

  // 递归处理子节点
  for (uint i = 0; i < 8; i++)
  {
    if (leaves_[i] != nullptr)
    {
      // 懒惰检查：只有子节点的点数足够多才处理
      if (leaves_[i]->temp_points_.size() > leaves_[i]->points_size_threshold_)
      {
        // 1. 尝试拟合平面
        init_plane(leaves_[i]->temp_points_, leaves_[i]->plane_ptr_);
        // 2. 判断结果
        if (leaves_[i]->plane_ptr_->is_plane_)
        {
          // 喜大普奔：子节点成功拟合成平面,标记为叶子
          leaves_[i]->octo_state_ = 0;
          // 如果点太多，锁定并清空内存（内存优化）
          if (leaves_[i]->temp_points_.size() > leaves_[i]->max_points_num_)
          {
            leaves_[i]->update_enable_ = false;
            std::vector<pointWithVar>().swap(leaves_[i]->temp_points_);
            new_points_ = 0;
          }
        }
        else
        {
          // 悲剧：子节点依然很乱，不是平面
          leaves_[i]->octo_state_ = 1; // 标记为中间节点
          // 递归：子节点再次调用 cut_octo_tree，继续切分！
          leaves_[i]->cut_octo_tree();
        }
        // 标记子节点已初始化
        leaves_[i]->init_octo_ = true;
        leaves_[i]->new_points_ = 0;
      }
    }
  }
}

void VoxelOctoTree::UpdateOctoTree(const pointWithVar &pv)
{
  // 1 未初始化状态
  if (!init_octo_)
  {
    new_points_++;
    temp_points_.push_back(pv);
    // 等攒够了点再初始化
    if (temp_points_.size() > points_size_threshold_)
    {
      init_octo_tree();
    }
  }
  else
  {
    // 2 已初始化,有平面节点
    if (plane_ptr_->is_plane_)
    {
      // 未锁定更新平面
      if (update_enable_)
      {
        new_points_++;
        temp_points_.push_back(pv);
        // 阈值 A：触发更新
        if (new_points_ > update_size_threshold_)
        {
          init_plane(temp_points_, plane_ptr_);
          new_points_ = 0;
        }
        // 阈值 B：触发锁定 (内存优化)
        if (temp_points_.size() >= max_points_num_)
        {
          update_enable_ = false;
          std::vector<pointWithVar>().swap(temp_points_);
          new_points_ = 0;
        }
      }
    }
    else
    {
      // 3 已初始化,无平面节点
      if (layer_ < max_layer_)
      {
        // octree还可以继续分裂
        int xyz[3] = {0, 0, 0};
        // 计算所属的象限
        if (pv.point_w[0] > voxel_center_[0])
        {
          xyz[0] = 1;
        }
        if (pv.point_w[1] > voxel_center_[1])
        {
          xyz[1] = 1;
        }
        if (pv.point_w[2] > voxel_center_[2])
        {
          xyz[2] = 1;
        }
        int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
        // 如果子节点存在，递归更行octree
        if (leaves_[leafnum] != nullptr)
        {
          leaves_[leafnum]->UpdateOctoTree(pv);
        }
        else
        {
          // 如果子节点不存在，创建新的子节点
          leaves_[leafnum] = std::make_shared<VoxelOctoTree>(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_, planer_threshold_);
          leaves_[leafnum]->layer_init_num_ = layer_init_num_;
          leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
          leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
          leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
          leaves_[leafnum]->quater_length_ = quater_length_ / 2;
          // 继续递归更新octree
          leaves_[leafnum]->UpdateOctoTree(pv);
        }
      }
      else
      {
        // octree不可以继续分裂
        if (update_enable_)
        {
          // 未锁定->攒点->更新平面
          new_points_++;
          temp_points_.push_back(pv);
          // 阈值 A：触发更新
          if (new_points_ > update_size_threshold_)
          {
            init_plane(temp_points_, plane_ptr_);
            new_points_ = 0;
          }
          // 阈值 B：触发锁定
          if (temp_points_.size() > max_points_num_)
          {
            update_enable_ = false;
            std::vector<pointWithVar>().swap(temp_points_);
            new_points_ = 0;
          }
        }
      }
    }
  }
}

VoxelOctoTree *VoxelOctoTree::find_correspond(Eigen::Vector3d pw)
{
  if (!init_octo_ || plane_ptr_->is_plane_ || (layer_ >= max_layer_))
    return this;

  int xyz[3] = {0, 0, 0};
  xyz[0] = pw[0] > voxel_center_[0] ? 1 : 0;
  xyz[1] = pw[1] > voxel_center_[1] ? 1 : 0;
  xyz[2] = pw[2] > voxel_center_[2] ? 1 : 0;
  int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];

  // printf("leafnum: %d. \n", leafnum);

  return (leaves_[leafnum] != nullptr) ? leaves_[leafnum]->find_correspond(pw) : this;
}

VoxelOctoTree *VoxelOctoTree::Insert(const pointWithVar &pv)
{
  if ((!init_octo_) || (init_octo_ && plane_ptr_->is_plane_) || (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ >= max_layer_)))
  {
    new_points_++;
    temp_points_.push_back(pv);
    return this;
  }

  if (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ < max_layer_))
  {
    int xyz[3] = {0, 0, 0};
    xyz[0] = pv.point_w[0] > voxel_center_[0] ? 1 : 0;
    xyz[1] = pv.point_w[1] > voxel_center_[1] ? 1 : 0;
    xyz[2] = pv.point_w[2] > voxel_center_[2] ? 1 : 0;
    int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
    if (leaves_[leafnum] != nullptr)
    {
      return leaves_[leafnum]->Insert(pv);
    }
    else
    {
      leaves_[leafnum] = std::make_shared<VoxelOctoTree>(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_, planer_threshold_);
      leaves_[leafnum]->layer_init_num_ = layer_init_num_;
      leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
      leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
      leaves_[leafnum]->quater_length_ = quater_length_ / 2;
      return leaves_[leafnum]->Insert(pv);
    }
  }
  return nullptr;
}

void VoxelMapManager::StateEstimation(StatesGroup &state_propagat)
{
  cross_mat_list_.clear();
  cross_mat_list_.reserve(feats_down_size_);
  body_cov_list_.clear();
  body_cov_list_.reserve(feats_down_size_);

  // build_residual_time = 0.0;
  // ekf_time = 0.0;
  // double t0 = omp_get_wtime();
  // 1. 预计算：点云坐标变换与初值准备
  for (size_t i = 0; i < feats_down_body_->size(); i++)
  {
    V3D point_this(feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z);
    if (point_this[2] == 0)
    {
      point_this[2] = 0.001;
    }
    M3D var;
    calcBodyCov(point_this, config_setting_.dept_err_, config_setting_.beam_err_, var); // 计算激光点的协方差矩阵
    body_cov_list_.push_back(var);
    point_this = extR_ * point_this + extT_; // 坐标系变换 Til*pl=pi
    M3D point_crossmat;
    point_crossmat << SKEW_SYM_MATRX(point_this); // 预计算激光点对应的反对称矩阵
    cross_mat_list_.push_back(point_crossmat);
  }
  // 此处赋值、后续再vio中会使用
  vector<pointWithVar>().swap(pv_list_);
  pv_list_.resize(feats_down_size_);

  int rematch_num = 0;
  MD(DIM_STATE, DIM_STATE)
  G, H_T_H, I_STATE;
  G.setZero();
  H_T_H.setZero();
  I_STATE.setIdentity();

  bool flg_EKF_inited, flg_EKF_converged, EKF_stop_flg = 0;
  // 2. 迭代循环
  // 2.1 状态传播与不确定度投影
  for (int iterCount = 0; iterCount < config_setting_.max_iterations_; iterCount++)
  {
    double total_residual = 0.0;
    pcl::PointCloud<pcl::PointXYZI>::Ptr world_lidar(new pcl::PointCloud<pcl::PointXYZI>);
    TransformLidar(state_.rot_end, state_.pos_end, feats_down_body_, world_lidar); // 坐标系变换到world
    M3D rot_var = state_.cov.block<3, 3>(0, 0);
    M3D t_var = state_.cov.block<3, 3>(3, 3);
    for (size_t i = 0; i < feats_down_body_->size(); i++)
    {
      pointWithVar &pv = pv_list_[i];
      pv.point_b << feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z;
      pv.point_w << world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z;

      M3D cov = body_cov_list_[i];                                                                                                   // 激光点的协方差
      M3D point_crossmat = cross_mat_list_[i];                                                                                       // 激光点的反对称矩阵
      cov = state_.rot_end * cov * state_.rot_end.transpose() + (-point_crossmat) * rot_var * (-point_crossmat.transpose()) + t_var; // 计算pw的协方差
      pv.var = cov;
      pv.body_var = body_cov_list_[i];
    }
    ptpl_list_.clear();

    // double t1 = omp_get_wtime();
    // 2.2 构建残差:点到平面的距离
    BuildResidualListOMP(pv_list_, ptpl_list_);

    // build_residual_time += omp_get_wtime() - t1;

    for (int i = 0; i < ptpl_list_.size(); i++)
    {
      total_residual += fabs(ptpl_list_[i].dis_to_plane_);
    }
    effct_feat_num_ = ptpl_list_.size();
    cout << "[ LIO ] Raw feature num: " << feats_undistort_->size() << ", downsampled feature num:" << feats_down_size_
         << " effective feature num: " << effct_feat_num_ << " average residual: " << total_residual / effct_feat_num_ << endl;

    /*** Computation of Measuremnt Jacobian matrix H and measurents covarience
     * 3 构建观测方程H和R矩阵
     * ***/
    MatrixXd Hsub(effct_feat_num_, 6);
    MatrixXd Hsub_T_R_inv(6, effct_feat_num_);
    VectorXd R_inv(effct_feat_num_);
    VectorXd meas_vec(effct_feat_num_);
    meas_vec.setZero();
    for (int i = 0; i < effct_feat_num_; i++)
    {
      auto &ptpl = ptpl_list_[i];
      V3D point_this(ptpl.point_b_);
      point_this = extR_ * point_this + extT_; // pi=Til*pl
      V3D point_body(ptpl.point_b_);
      M3D point_crossmat;
      point_crossmat << SKEW_SYM_MATRX(point_this); //[pi]x

      /*** get the normal vector of closest surface/corner ***/

      V3D point_world = state_propagat.rot_end * point_this + state_propagat.pos_end;
      // 残差关于平面参数的雅可比矩阵：
      // r=n^t(pw-c), r/n=pw-c, r/c=-n
      Eigen::Matrix<double, 1, 6> J_nq;
      J_nq.block<1, 3>(0, 0) = point_world - ptpl_list_[i].center_;
      J_nq.block<1, 3>(0, 3) = -ptpl_list_[i].normal_;

      M3D var;
      // V3D normal_b = state_.rot_end.inverse() * ptpl_list_[i].normal_;
      // V3D point_b = ptpl_list_[i].point_b_;
      // double cos_theta = fabs(normal_b.dot(point_b) / point_b.norm());
      // ptpl_list_[i].body_cov_ = ptpl_list_[i].body_cov_ * (1.0 / cos_theta) * (1.0 / cos_theta);

      // point_w cov
      // var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose() +
      //       state_propagat.cov.block<3, 3>(3, 3) + (-point_crossmat) * state_propagat.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose();

      // point_w cov (another_version)
      // var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose() +
      //       state_propagat.cov.block<3, 3>(3, 3) - point_crossmat * state_propagat.cov.block<3, 3>(0, 0) * point_crossmat;

      // point_body cov
      // 总方差 = 地图平面的不确定性 + 当前点测量的不确定性
      // 计算pw的协方差：cov_pw = (Rwb*Rbl)*cov_lidar*(Rwb*Rbl)^t
      var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose();
      // 平面不确定性
      double sigma_l = J_nq * ptpl_list_[i].plane_var_ * J_nq.transpose();
      // 计算总观测权重：weight = 1/(map_uncertainty+projected_sensor_noise)=1/(sigma_const^2+sigma_map^2+n^t*cov_p_w*n)
      R_inv(i) = 1.0 / (0.001 + sigma_l + ptpl_list_[i].normal_.transpose() * var * ptpl_list_[i].normal_);
      // R_inv(i) = 1.0 / (sigma_l + ptpl_list_[i].normal_.transpose() * var * ptpl_list_[i].normal_);

      /*** calculate the Measuremnt Jacobian matrix H
       * 残差关于位姿的雅可比矩阵公式推导
       * r=n^t(pw-c)=n^t*pw+d=n^t(R*pb+t)+d
       * r'=n^t*R'*pb=n^t*R*(I+[delta_theta]x)*pb=n^t*R*pb+n^t*R*[delta_theta]x*pb=n^t*R*pb-n^t*R*[pb]x*delta_theta
       * delta_r/delta_t=[n^t]^t=n
       * delta_r/delta_R=[-n^t*R*[pb]x]^t=[[pb]x]^t*R^t*[-n]=[pb]x*R^t*n
       * ***/
      V3D A(point_crossmat * state_.rot_end.transpose() * ptpl_list_[i].normal_);
      // 残差关于位姿的雅可比矩阵赋值
      Hsub.row(i) << VEC_FROM_ARRAY(A), ptpl_list_[i].normal_[0], ptpl_list_[i].normal_[1], ptpl_list_[i].normal_[2];
      // 构建加权雅可比矩阵的转置H^T*R_inv：这里的normal_=delta_r/delta_t
      Hsub_T_R_inv.col(i) << A[0] * R_inv(i), A[1] * R_inv(i), A[2] * R_inv(i), ptpl_list_[i].normal_[0] * R_inv(i),
          ptpl_list_[i].normal_[1] * R_inv(i), ptpl_list_[i].normal_[2] * R_inv(i);
      // 残差赋值
      meas_vec(i) = -ptpl_list_[i].dis_to_plane_;
    }
    EKF_stop_flg = false;
    flg_EKF_converged = false;
    /*** Iterative Kalman Filter Update
     * 4 迭代卡尔曼滤波器更新***/
    MatrixXd K(DIM_STATE, effct_feat_num_);
    // auto &&Hsub_T = Hsub.transpose();
    // 观测数据的梯度方向HTz
    auto &&HTz = Hsub_T_R_inv * meas_vec;
    // fout_dbg<<"HTz: "<<HTz<<endl;
    // 观测数据的海森矩阵 HT*R_inv*H
    H_T_H.block<6, 6>(0, 0) = Hsub_T_R_inv * Hsub;
    // EigenSolver<Matrix<double, 6, 6>> es(H_T_H.block<6,6>(0,0));
    // 计算后验协方差矩阵：K1 = (H^t*R_inv*H+P_inv)^-1
    MD(DIM_STATE, DIM_STATE) &&K_1 = (H_T_H.block<DIM_STATE, DIM_STATE>(0, 0) + state_.cov.block<DIM_STATE, DIM_STATE>(0, 0).inverse()).inverse();
    // 引入了一个中间变量 G
    G.block<DIM_STATE, 6>(0, 0) = K_1.block<DIM_STATE, 6>(0, 0) * H_T_H.block<6, 6>(0, 0);
    // 先验偏差：当前迭代状态偏离先验状态的距离:dp=x_pred-x
    auto vec = state_propagat - state_;
    VD(DIM_STATE)
    /*
    计算修正量dx
    (H^t*R_inv*H+P_inv)*delta_x = H^t*R_invz+P_inv*dp
    delta_x=K1(H^t*R_invz+P_inv*dp)=K1*H^t*R_invz+k1*P_inv*dp
    K1*P_inv=I-G
    delta_x=K1*H^t*R_invz+(I-G)*dp
    */
    solution = K_1.block<DIM_STATE, 6>(0, 0) * HTz + vec.block<DIM_STATE, 1>(0, 0) - G.block<DIM_STATE, 6>(0, 0) * vec.block<6, 1>(0, 0);
    int minRow, minCol;
    // 更新状态量
    state_ += solution;
    auto rot_add = solution.block<3, 1>(0, 0);
    auto t_add = solution.block<3, 1>(3, 0);
    if ((rot_add.norm() * 57.3 < 0.01) && (t_add.norm() * 100 < 0.015))
    {
      flg_EKF_converged = true;
    }
    V3D euler_cur = state_.rot_end.eulerAngles(2, 1, 0);

    /*** Rematch Judgement ***/

    if (flg_EKF_converged || ((rematch_num == 0) && (iterCount == (config_setting_.max_iterations_ - 2))))
    {
      rematch_num++;
    }

    /*** Convergence Judgements and Covariance Update ***/
    if (!EKF_stop_flg && (rematch_num >= 2 || (iterCount == config_setting_.max_iterations_ - 1)))
    {
      /*** Covariance Update
       * P_k+1 = (I-K*H^t*R_inv*H)*P_k***/
      // _state.cov = (I_STATE - G) * _state.cov;
      state_.cov.block<DIM_STATE, DIM_STATE>(0, 0) =
          (I_STATE.block<DIM_STATE, DIM_STATE>(0, 0) - G.block<DIM_STATE, DIM_STATE>(0, 0)) * state_.cov.block<DIM_STATE, DIM_STATE>(0, 0);
      // total_distance += (_state.pos_end - position_last).norm();
      position_last_ = state_.pos_end; // 记录最终位置供下一次优化使用
      geoQuat_ = tf::createQuaternionMsgFromRollPitchYaw(euler_cur(0), euler_cur(1), euler_cur(2));

      // VD(DIM_STATE) K_sum  = K.rowwise().sum();
      // VD(DIM_STATE) P_diag = _state.cov.diagonal();
      EKF_stop_flg = true;
    }
    if (EKF_stop_flg)
      break;
  }

  // double t2 = omp_get_wtime();
  // scan_count++;
  // ekf_time = t2 - t0 - build_residual_time;

  // ave_build_residual_time = ave_build_residual_time * (scan_count - 1) / scan_count + build_residual_time / scan_count;
  // ave_ekf_time = ave_ekf_time * (scan_count - 1) / scan_count + ekf_time / scan_count;

  // cout << "[ Mapping ] ekf_time: " << ekf_time << "s, build_residual_time: " << build_residual_time << "s" << endl;
  // cout << "[ Mapping ] ave_ekf_time: " << ave_ekf_time << "s, ave_build_residual_time: " << ave_build_residual_time << "s" << endl;
}

void VoxelMapManager::TransformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud,
                                     pcl::PointCloud<pcl::PointXYZI>::Ptr &trans_cloud)
{
  pcl::PointCloud<pcl::PointXYZI>().swap(*trans_cloud);
  trans_cloud->reserve(input_cloud->size());
  for (size_t i = 0; i < input_cloud->size(); i++)
  {
    pcl::PointXYZINormal p_c = input_cloud->points[i];
    Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
    p = (rot * (extR_ * p + extT_) + t); // pw = Twi*Til*pl
    pcl::PointXYZI pi;
    pi.x = p(0);
    pi.y = p(1);
    pi.z = p(2);
    pi.intensity = p_c.intensity;
    trans_cloud->points.push_back(pi);
  }
}

// void VoxelMapManager::BuildVoxelMap()
// {
//   float voxel_size = config_setting_.max_voxel_size_;
//   float planer_threshold = config_setting_.planner_threshold_;
//   int max_layer = config_setting_.max_layer_;
//   int max_points_num = config_setting_.max_points_num_;
//   std::vector<int> layer_init_num = config_setting_.layer_init_num_;

//   std::vector<pointWithVar> input_points;

//   for (size_t i = 0; i < feats_down_world_->size(); i++)
//   {
//     pointWithVar pv;
//     pv.point_w << feats_down_world_->points[i].x, feats_down_world_->points[i].y, feats_down_world_->points[i].z;
//     V3D point_this(feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z);
//     M3D var;
//     // 计算激光点的协方差矩阵
//     calcBodyCov(point_this, config_setting_.dept_err_, config_setting_.beam_err_, var);
//     M3D point_crossmat;
//     point_crossmat << SKEW_SYM_MATRX(point_this);
//     // 误差传播：计算pw的协方差矩阵
//     var = (state_.rot_end * extR_) * var * (state_.rot_end * extR_).transpose() +
//           (-point_crossmat) * state_.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() + state_.cov.block<3, 3>(3, 3);
//     pv.var = var;
//     input_points.push_back(pv);
//   }

//   uint plsize = input_points.size();
//   for (uint i = 0; i < plsize; i++)
//   {
//     const pointWithVar p_v = input_points[i];
//     float loc_xyz[3];
//     // 计算体素索引
//     for (int j = 0; j < 3; j++)
//     {
//       loc_xyz[j] = p_v.point_w[j] / voxel_size;
//       if (loc_xyz[j] < 0)
//       {
//         loc_xyz[j] -= 1.0; /*向下取整修正*/
//       }
//     }
//     VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
//     auto iter = voxel_map_lookup_.find(position);
//     if (iter != voxel_map_lookup_.end())
//     {
//       // 情况 A: 体素已存在 -> 直接把点塞进去
//       voxel_map_[position]->temp_points_.push_back(p_v);
//       voxel_map_[position]->new_points_++;
//     }
//     else
//     {
//       // 情况 B: 新体素 -> 开辟内存，初始化 Octree，再塞进去
//       std::shared_ptr<VoxelOctoTree> octo_tree = std::make_shared<VoxelOctoTree>(max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);
//       voxel_map_[position] = octo_tree;
//       voxel_map_[position]->quater_length_ = voxel_size / 4;
//       voxel_map_[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
//       voxel_map_[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
//       voxel_map_[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
//       voxel_map_[position]->temp_points_.push_back(p_v);
//       voxel_map_[position]->new_points_++;
//       voxel_map_[position]->layer_init_num_ = layer_init_num;
//     }
//   }
//   for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); ++iter)
//   {
//     // 体素内octree初始化
//     iter->second->init_octo_tree();
//   }
// }

void VoxelMapManager::BuildVoxelMap()
{
  // --- 变量初始化和配置读取 ---
  float voxel_size = config_setting_.max_voxel_size_;
  float planer_threshold = config_setting_.planner_threshold_;
  int max_layer = config_setting_.max_layer_;
  int max_points_num = config_setting_.max_points_num_;
  std::vector<int> layer_init_num = config_setting_.layer_init_num_;

  std::vector<pointWithVar> input_points;

  // --- 阶段 1: 计算误差并准备点云数据 ---
  for (size_t i = 0; i < feats_down_world_->size(); i++)
  {
    pointWithVar pv;
    // 获取世界坐标系下的点
    pv.point_w << feats_down_world_->points[i].x, feats_down_world_->points[i].y, feats_down_world_->points[i].z;
    // 获取载体坐标系下的点
    V3D point_this(feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z);
    M3D var;

    // 计算激光点的协方差矩阵 (假设 calcBodyCov 已定义)
    calcBodyCov(point_this, config_setting_.dept_err_, config_setting_.beam_err_, var);
    M3D point_crossmat;
    point_crossmat << SKEW_SYM_MATRX(point_this);

    // 误差传播：计算世界坐标系下的点 pv.var 协方差矩阵
    // var = R_w_b * var_b * R_w_b^T + J_R * cov_R * J_R^T + J_t * cov_t * J_t^T
    // 此处简化为：R_w_l * var_l * R_w_l^T + J_pos * cov_pos * J_pos^T
    var = (state_.rot_end * extR_) * var * (state_.rot_end * extR_).transpose() +
          (-point_crossmat) * state_.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() + state_.cov.block<3, 3>(3, 3);
    pv.var = var;
    input_points.push_back(pv);
  }

  // --- 阶段 2: 插入/更新体素并应用 LRU 策略 ---
  uint plsize = input_points.size();
  for (uint i = 0; i < plsize; i++)
  {
    const pointWithVar p_v = input_points[i];
    float loc_xyz[3];

    // 计算体素索引
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = p_v.point_w[j] / voxel_size;
      if (loc_xyz[j] < 0)
      {
        loc_xyz[j] -= 1.0; /*向下取整修正*/
      }
    }

    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);

    // 在 LRU 查找表中查找体素
    auto iter = voxel_map_lookup_.find(position);

    if (iter != voxel_map_lookup_.end())
    {
      // --- 情况 A: LRU 命中 (体素已存在) ---

      // A1. LRU 提升：将该体素节点移动到列表头部
      // iter->second 是 list 节点的迭代器
      voxel_map_.splice(voxel_map_.begin(), voxel_map_, iter->second);

      // A2. 获取 VoxelOctoTree 裸指针并更新内容
      // iter->second->second 是 std::unique_ptr，用 .get() 获取裸指针
      VoxelOctoTree *voxel = iter->second->second.get();
      voxel->temp_points_.push_back(p_v);
      voxel->new_points_++;
    }
    else
    {
      // --- 情况 B: LRU 缺失 (新体素) ---

      // B1. 创建 VoxelOctoTree (使用 std::make_unique 保持独占所有权)
      std::shared_ptr<VoxelOctoTree> octo_tree =
          std::make_shared<VoxelOctoTree>(max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);

      // B2. 初始化体素参数
      octo_tree->quater_length_ = voxel_size / 4.0f;
      octo_tree->voxel_center_[0] = (0.5 + position.x) * voxel_size;
      octo_tree->voxel_center_[1] = (0.5 + position.y) * voxel_size;
      octo_tree->voxel_center_[2] = (0.5 + position.z) * voxel_size;
      octo_tree->layer_init_num_ = layer_init_num;
      octo_tree->temp_points_.push_back(p_v);
      octo_tree->new_points_++;

      // B3. 插入到 LRU 链表头部
      // 必须使用 std::move 转移所有权到 list 中
      voxel_map_.emplace_front(position, std::move(octo_tree));

      // B4. 更新查找表：存储新节点（list头部）的迭代器
      voxel_map_lookup_[position] = voxel_map_.begin();

      // B5. LRU 淘汰：检查并移除最久未使用的体素
      if (voxel_map_.size() > MAX_VOXEL_NUM)
      {
        auto old_it = std::prev(voxel_map_.end());
        VOXEL_LOCATION old_pos = old_it->first;

        // 从查找表中删除记录
        voxel_map_lookup_.erase(old_pos);

        // 从链表中移除尾部节点。unique_ptr 自动释放内存。
        voxel_map_.pop_back();
      }
    }
  }

  // --- 阶段 3: 初始化 Octree ---
  // 遍历 LRU 链表中的所有体素并初始化 Octree
  // 必须使用引用 'const auto&' 来避免复制 unique_ptr
  for (auto const &pair : voxel_map_)
  {
    // pair.second 是 std::unique_ptr，用 .get() 获取裸指针
    pair.second->init_octo_tree();
  }
}

V3F VoxelMapManager::RGBFromVoxel(const V3D &input_point)
{
  int64_t loc_xyz[3];
  for (int j = 0; j < 3; j++)
  {
    loc_xyz[j] = floor(input_point[j] / config_setting_.max_voxel_size_);
  }

  VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
  int64_t ind = loc_xyz[0] + loc_xyz[1] + loc_xyz[2];
  uint k((ind + 100000) % 3);
  V3F RGB((k == 0) * 255.0, (k == 1) * 255.0, (k == 2) * 255.0);
  // cout<<"RGB: "<<RGB.transpose()<<endl;
  return RGB;
}

// void VoxelMapManager::UpdateVoxelMap(const std::vector<pointWithVar> &input_points)
// {
//   float voxel_size = config_setting_.max_voxel_size_;
//   float planer_threshold = config_setting_.planner_threshold_;
//   int max_layer = config_setting_.max_layer_;
//   int max_points_num = config_setting_.max_points_num_;
//   std::vector<int> layer_init_num = config_setting_.layer_init_num_;
//   uint plsize = input_points.size();
//   //循环访问每个点，更新体素地图
//   for (uint i = 0; i < plsize; i++)
//   {
//     const pointWithVar p_v = input_points[i];
//     float loc_xyz[3];
//     //计算所在的体素坐标
//     for (int j = 0; j < 3; j++)
//     {
//       loc_xyz[j] = p_v.point_w[j] / voxel_size;
//       if (loc_xyz[j] < 0) { loc_xyz[j] -= 1.0; }
//     }
//     VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
//     auto iter = voxel_map_.find(position);
//     // 如果在voxel_map_中找到对应的体素，则更新该体素的octree
//     if (iter != voxel_map_.end()) { voxel_map_[position]->UpdateOctoTree(p_v); }
//     else
//     {
//       //如果找不到对应的体素，则新建一个体素，并更新该体素的octree
//       VoxelOctoTree *octo_tree = new VoxelOctoTree(max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);
//       voxel_map_[position] = octo_tree;
//       voxel_map_[position]->layer_init_num_ = layer_init_num;
//       voxel_map_[position]->quater_length_ = voxel_size / 4;
//       voxel_map_[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
//       voxel_map_[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
//       voxel_map_[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
//       voxel_map_[position]->UpdateOctoTree(p_v);
//     }
//   }
// }

void VoxelMapManager::UpdateVoxelMap(const std::vector<pointWithVar> &input_points)
{
  float voxel_size = config_setting_.max_voxel_size_;
  float planer_threshold = config_setting_.planner_threshold_;
  int max_layer = config_setting_.max_layer_;
  int max_points_num = config_setting_.max_points_num_;
  std::vector<int> layer_init_num = config_setting_.layer_init_num_;
  uint plsize = input_points.size();

  // 循环访问每个点，更新体素地图
  for (uint i = 0; i < plsize; i++)
  {
    const pointWithVar p_v = input_points[i];
    float loc_xyz[3];

    // 1. 计算所在的体素坐标
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = p_v.point_w[j] / voxel_size;
      if (loc_xyz[j] < 0)
      {
        loc_xyz[j] -= 1.0f;
      }
    }

    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);

    // 在 LRU 查找表中查找该体素
    auto iter = voxel_map_lookup_.find(position);

    // 如果找到对应的体素 (LRU 命中)
    if (iter != voxel_map_lookup_.end())
    {
      // -------- A. LRU 命中：更新访问顺序 + 更新内容 --------

      // A1. LRU 提升：将该体素节点（通过迭代器 iter->second）移动到列表头部
      // std::list::splice 是 O(1) 操作，只移动节点，不复制内存。
      voxel_map_.splice(voxel_map_.begin(), voxel_map_, iter->second);

      // A2. 更新内容：获取体素指针并更新其八叉树
      // iter->second->second 是 std::unique_ptr<VoxelOctoTree>
      VoxelOctoTree *voxel = iter->second->second.get(); // 使用 .get() 获取裸指针进行操作
      voxel->UpdateOctoTree(p_v);
    }
    else
    {
      // -------- B. LRU 缺失：新建体素并插入到头部 --------

      // B1. 新建 VoxelOctoTree 并使用智能指针管理内存
      // 使用 std::make_unique 创建 VoxelPtr
      std::shared_ptr<VoxelOctoTree> octo_tree_ptr = std::make_shared<VoxelOctoTree>(
          max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);

      // B2. 初始化体素参数
      octo_tree_ptr->layer_init_num_ = layer_init_num;
      octo_tree_ptr->quater_length_ = voxel_size / 4.0f;
      octo_tree_ptr->voxel_center_[0] = (0.5f + position.x) * voxel_size;
      octo_tree_ptr->voxel_center_[1] = (0.5f + position.y) * voxel_size;
      octo_tree_ptr->voxel_center_[2] = (0.5f + position.z) * voxel_size;
      octo_tree_ptr->UpdateOctoTree(p_v);

      // B3. 插入到 LRU 链表头部
      // 必须使用 std::move 来转移 octo_tree_ptr 的所有权到 list 中
      voxel_map_.emplace_front(position, std::move(octo_tree_ptr));

      // B4. 更新查找表
      // 存储新节点（list头部）的迭代器
      voxel_map_lookup_[position] = voxel_map_.begin();

      // -------- C. 淘汰策略：检查是否超出体素上限 --------
      if (voxel_map_.size() > MAX_VOXEL_NUM)
      {
        // C1. 获取最久未使用的体素 (列表尾部)
        auto old_it = std::prev(voxel_map_.end());
        VOXEL_LOCATION old_pos = old_it->first;

        // C2. 从哈希表中删除记录
        voxel_map_lookup_.erase(old_pos);

        // C3. 从链表中移除尾部节点
        // **关键：移除时，std::unique_ptr 会自动释放 VoxelOctoTree 的内存。**
        voxel_map_.pop_back();

        // 【新增】：每淘汰一定数量（例如100个）或者每帧，强制回收内存碎片
        // 注意：malloc_trim 有一定开销，不要过于频繁调用，建议加个计数器
        static int trim_counter = 0;
        if (++trim_counter > 1000)
        {
          malloc_trim(0); // 强制将空闲堆内存归还给操作系统
          trim_counter = 0;
        }
      }
    }
  }
}

void VoxelMapManager::BuildResidualListOMP(std::vector<pointWithVar> &pv_list, std::vector<PointToPlane> &ptpl_list)
{
  int max_layer = config_setting_.max_layer_;
  double voxel_size = config_setting_.max_voxel_size_;
  double sigma_num = config_setting_.sigma_num_;
  std::mutex mylock;
  ptpl_list.clear();
  std::vector<PointToPlane> all_ptpl_list(pv_list.size());
  std::vector<bool> useful_ptpl(pv_list.size());
  std::vector<size_t> index(pv_list.size());
  for (size_t i = 0; i < index.size(); ++i)
  {
    index[i] = i;
    useful_ptpl[i] = false;
  }
#ifdef MP_EN
  omp_set_num_threads(MP_PROC_NUM);
#pragma omp parallel for
#endif
  // 遍历每个点到平面的距离
  for (int i = 0; i < index.size(); i++)
  {
    pointWithVar &pv = pv_list[i];
    float loc_xyz[3];
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = pv.point_w[j] / voxel_size; // 世界坐标 -> 体素坐标
      if (loc_xyz[j] < 0)
      {
        loc_xyz[j] -= 1.0; /*处理负坐标向下取整问题*/
      }
    }
    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    auto iter = voxel_map_lookup_.find(position); // 找到对应的体素
    if (iter != voxel_map_lookup_.end())
    {
      VoxelOctoTree *current_octo = iter->second->second.get();
      PointToPlane single_ptpl;
      bool is_sucess = false;
      double prob = 0;
      build_single_residual(pv, current_octo, 0, is_sucess, prob, single_ptpl); // 当前体素查询匹配结果
      // 未匹配成功，则在临近体素查询
      if (!is_sucess)
      {
        VOXEL_LOCATION near_position = position;
        if (loc_xyz[0] > (current_octo->voxel_center_[0] + current_octo->quater_length_))
        {
          near_position.x = near_position.x + 1;
        }
        else if (loc_xyz[0] < (current_octo->voxel_center_[0] - current_octo->quater_length_))
        {
          near_position.x = near_position.x - 1;
        }
        if (loc_xyz[1] > (current_octo->voxel_center_[1] + current_octo->quater_length_))
        {
          near_position.y = near_position.y + 1;
        }
        else if (loc_xyz[1] < (current_octo->voxel_center_[1] - current_octo->quater_length_))
        {
          near_position.y = near_position.y - 1;
        }
        if (loc_xyz[2] > (current_octo->voxel_center_[2] + current_octo->quater_length_))
        {
          near_position.z = near_position.z + 1;
        }
        else if (loc_xyz[2] < (current_octo->voxel_center_[2] - current_octo->quater_length_))
        {
          near_position.z = near_position.z - 1;
        }
        auto iter_near = voxel_map_lookup_.find(near_position); // 临近体素查询
        if (iter_near != voxel_map_lookup_.end())
        {
          build_single_residual(pv, iter_near->second->second.get(), 0, is_sucess, prob, single_ptpl);
        }
      }
      // 匹配成功，则记录匹配成功的残差
      if (is_sucess)
      {
        mylock.lock();
        useful_ptpl[i] = true;
        all_ptpl_list[i] = single_ptpl; /*记录匹配成功的残差*/
        mylock.unlock();
      }
      else
      {
        mylock.lock();
        useful_ptpl[i] = false;
        mylock.unlock();
      }
    }
  }
  for (size_t i = 0; i < useful_ptpl.size(); i++)
  {
    if (useful_ptpl[i])
    {
      ptpl_list.push_back(all_ptpl_list[i]); /*收集匹配成功的残差*/
    }
  }
}

void VoxelMapManager::build_single_residual(pointWithVar &pv, const VoxelOctoTree *current_octo, const int current_layer, bool &is_sucess,
                                            double &prob, PointToPlane &single_ptpl)
{
  int max_layer = config_setting_.max_layer_;
  double sigma_num = config_setting_.sigma_num_;

  double radius_k = 3;
  Eigen::Vector3d p_w = pv.point_w;
  // 当前节点是一个平面
  if (current_octo->plane_ptr_->is_plane_)
  {
    VoxelPlane &plane = *current_octo->plane_ptr_;
    Eigen::Vector3d p_world_to_center = p_w - plane.center_;
    // 点到平面的垂直距离
    float dis_to_plane = fabs(plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_);
    // 点到平面中心的欧氏距离
    float dis_to_center = (plane.center_(0) - p_w(0)) * (plane.center_(0) - p_w(0)) + (plane.center_(1) - p_w(1)) * (plane.center_(1) - p_w(1)) +
                          (plane.center_(2) - p_w(2)) * (plane.center_(2) - p_w(2));
    // 点在平面上的投影点到平面中心的距离
    float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);
    // 点必须落在以平面中心为圆心、3倍平面半径为半径的圆盘范围内
    if (range_dis <= radius_k * plane.radius_)
    {
      Eigen::Matrix<double, 1, 6> J_nq;
      J_nq.block<1, 3>(0, 0) = p_w - plane.center_;
      J_nq.block<1, 3>(0, 3) = -plane.normal_;
      double sigma_l = J_nq * plane.plane_var_ * J_nq.transpose();
      // 计算联合方差 Sigma=J*Sigma_plane*J^T+N^T*Sigma_point*N
      sigma_l += plane.normal_.transpose() * pv.var * plane.normal_;
      // 马哈拉诺比斯距离判断
      if (dis_to_plane < sigma_num * sqrt(sigma_l))
      {
        is_sucess = true;
        // 计算匹配概率，并保留概率最高的结果
        double this_prob = 1.0 / (sqrt(sigma_l)) * exp(-0.5 * dis_to_plane * dis_to_plane / sigma_l);
        if (this_prob > prob)
        {
          prob = this_prob;
          pv.normal = plane.normal_;
          single_ptpl.body_cov_ = pv.body_var;
          single_ptpl.point_b_ = pv.point_b;
          single_ptpl.point_w_ = pv.point_w;
          single_ptpl.plane_var_ = plane.plane_var_;
          single_ptpl.normal_ = plane.normal_;
          single_ptpl.center_ = plane.center_;
          single_ptpl.d_ = plane.d_;
          single_ptpl.layer_ = current_layer;
          single_ptpl.dis_to_plane_ = plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_;
        }
        return;
      }
      else
      {
        // is_sucess = false;
        return;
      }
    }
    else
    {
      // is_sucess = false;
      return;
    }
  }
  else
  {
    // 当前节点不是平面
    if (current_layer < max_layer)
    {
      // 递归搜索子节点
      for (size_t leafnum = 0; leafnum < 8; leafnum++)
      {
        if (current_octo->leaves_[leafnum] != nullptr)
        {

          std::shared_ptr<VoxelOctoTree> leaf_octo = current_octo->leaves_[leafnum];
          // 递归调用自己
          build_single_residual(pv, leaf_octo.get(), current_layer + 1, is_sucess, prob, single_ptpl);
        }
      }
      return;
    }
    else
    {
      return;
    }
  }
}

void VoxelMapManager::pubVoxelMap()
{
  double max_trace = 0.25;
  double pow_num = 0.2;
  ros::Rate loop(500);
  float use_alpha = 0.8;
  visualization_msgs::MarkerArray voxel_plane;
  voxel_plane.markers.reserve(1000000);
  std::vector<VoxelPlane> pub_plane_list;
  for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); iter++)
  {
    GetUpdatePlane(iter->second, config_setting_.max_layer_, pub_plane_list);
  }
  for (size_t i = 0; i < pub_plane_list.size(); i++)
  {
    V3D plane_cov = pub_plane_list[i].plane_var_.block<3, 3>(0, 0).diagonal();
    double trace = plane_cov.sum();
    if (trace >= max_trace)
    {
      trace = max_trace;
    }
    trace = trace * (1.0 / max_trace);
    trace = pow(trace, pow_num);
    uint8_t r, g, b;
    mapJet(trace, 0, 1, r, g, b);
    Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
    double alpha;
    if (pub_plane_list[i].is_plane_)
    {
      alpha = use_alpha;
    }
    else
    {
      alpha = 0;
    }
    pubSinglePlane(voxel_plane, "plane", pub_plane_list[i], alpha, plane_rgb);
  }
  voxel_map_pub_.publish(voxel_plane);
  loop.sleep();
}

void VoxelMapManager::GetUpdatePlane(const std::shared_ptr<VoxelOctoTree> current_octo, const int pub_max_voxel_layer, std::vector<VoxelPlane> &plane_list)
{
  if (current_octo->layer_ > pub_max_voxel_layer)
  {
    return;
  }
  if (current_octo->plane_ptr_->is_update_)
  {
    plane_list.push_back(*current_octo->plane_ptr_);
  }
  if (current_octo->layer_ < current_octo->max_layer_)
  {
    if (!current_octo->plane_ptr_->is_plane_)
    {
      for (size_t i = 0; i < 8; i++)
      {
        if (current_octo->leaves_[i] != nullptr)
        {
          GetUpdatePlane(current_octo->leaves_[i], pub_max_voxel_layer, plane_list);
        }
      }
    }
  }
  return;
}

void VoxelMapManager::pubSinglePlane(visualization_msgs::MarkerArray &plane_pub, const std::string plane_ns, const VoxelPlane &single_plane,
                                     const float alpha, const Eigen::Vector3d rgb)
{
  visualization_msgs::Marker plane;
  plane.header.frame_id = "camera_init";
  plane.header.stamp = ros::Time();
  plane.ns = plane_ns;
  plane.id = single_plane.id_;
  plane.type = visualization_msgs::Marker::CYLINDER;
  plane.action = visualization_msgs::Marker::ADD;
  plane.pose.position.x = single_plane.center_[0];
  plane.pose.position.y = single_plane.center_[1];
  plane.pose.position.z = single_plane.center_[2];
  geometry_msgs::Quaternion q;
  CalcVectQuation(single_plane.x_normal_, single_plane.y_normal_, single_plane.normal_, q);
  plane.pose.orientation = q;
  plane.scale.x = 3 * sqrt(single_plane.max_eigen_value_);
  plane.scale.y = 3 * sqrt(single_plane.mid_eigen_value_);
  plane.scale.z = 2 * sqrt(single_plane.min_eigen_value_);
  plane.color.a = alpha;
  plane.color.r = rgb(0);
  plane.color.g = rgb(1);
  plane.color.b = rgb(2);
  plane.lifetime = ros::Duration();
  plane_pub.markers.push_back(plane);
}

void VoxelMapManager::CalcVectQuation(const Eigen::Vector3d &x_vec, const Eigen::Vector3d &y_vec, const Eigen::Vector3d &z_vec,
                                      geometry_msgs::Quaternion &q)
{
  Eigen::Matrix3d rot;
  rot << x_vec(0), x_vec(1), x_vec(2), y_vec(0), y_vec(1), y_vec(2), z_vec(0), z_vec(1), z_vec(2);
  Eigen::Matrix3d rotation = rot.transpose();
  Eigen::Quaterniond eq(rotation);
  q.w = eq.w();
  q.x = eq.x();
  q.y = eq.y();
  q.z = eq.z();
}

void VoxelMapManager::mapJet(double v, double vmin, double vmax, uint8_t &r, uint8_t &g, uint8_t &b)
{
  r = 255;
  g = 255;
  b = 255;

  if (v < vmin)
  {
    v = vmin;
  }

  if (v > vmax)
  {
    v = vmax;
  }

  double dr, dg, db;

  if (v < 0.1242)
  {
    db = 0.504 + ((1. - 0.504) / 0.1242) * v;
    dg = dr = 0.;
  }
  else if (v < 0.3747)
  {
    db = 1.;
    dr = 0.;
    dg = (v - 0.1242) * (1. / (0.3747 - 0.1242));
  }
  else if (v < 0.6253)
  {
    db = (0.6253 - v) * (1. / (0.6253 - 0.3747));
    dg = 1.;
    dr = (v - 0.3747) * (1. / (0.6253 - 0.3747));
  }
  else if (v < 0.8758)
  {
    db = 0.;
    dr = 1.;
    dg = (0.8758 - v) * (1. / (0.8758 - 0.6253));
  }
  else
  {
    db = 0.;
    dg = 0.;
    dr = 1. - (v - 0.8758) * ((1. - 0.504) / (1. - 0.8758));
  }

  r = (uint8_t)(255 * dr);
  g = (uint8_t)(255 * dg);
  b = (uint8_t)(255 * db);
}

void VoxelMapManager::mapSliding()
{
  if ((position_last_ - last_slide_position).norm() < config_setting_.sliding_thresh)
  {
    std::cout << RED << "[DEBUG]: Last sliding length " << (position_last_ - last_slide_position).norm() << RESET << "\n";
    return;
  }

  // get global id now
  last_slide_position = position_last_;
  double t_sliding_start = omp_get_wtime();
  float loc_xyz[3];
  for (int j = 0; j < 3; j++)
  {
    loc_xyz[j] = position_last_[j] / config_setting_.max_voxel_size_;
    if (loc_xyz[j] < 0)
    {
      loc_xyz[j] -= 1.0;
    }
  }
  // VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);//discrete global
  clearMemOutOfMap((int64_t)loc_xyz[0] + config_setting_.half_map_size, (int64_t)loc_xyz[0] - config_setting_.half_map_size,
                   (int64_t)loc_xyz[1] + config_setting_.half_map_size, (int64_t)loc_xyz[1] - config_setting_.half_map_size,
                   (int64_t)loc_xyz[2] + config_setting_.half_map_size, (int64_t)loc_xyz[2] - config_setting_.half_map_size);
  double t_sliding_end = omp_get_wtime();
  std::cout << RED << "[DEBUG]: Map sliding using " << t_sliding_end - t_sliding_start << " secs" << RESET << "\n";
  return;
}

void VoxelMapManager::clearMemOutOfMap(const int &x_max, const int &x_min, const int &y_max, const int &y_min, const int &z_max, const int &z_min)
{
  int delete_voxel_cout = 0;
  // double delete_time = 0;
  // double last_delete_time = 0;
  for (auto it = voxel_map_.begin(); it != voxel_map_.end();)
  {
    const VOXEL_LOCATION &loc = it->first;
    bool should_remove = loc.x > x_max || loc.x < x_min || loc.y > y_max || loc.y < y_min || loc.z > z_max || loc.z < z_min;
    if (should_remove)
    {
      // last_delete_time = omp_get_wtime();
      // delete it->second;
      it = voxel_map_.erase(it);
      // delete_time += omp_get_wtime() - last_delete_time;
      delete_voxel_cout++;
    }
    else
    {
      ++it;
    }
  }
  std::cout << RED << "[DEBUG]: Delete " << delete_voxel_cout << " root voxels" << RESET << "\n";
  // std::cout<<RED<<"[DEBUG]: Delete "<<delete_voxel_cout<<" voxels using "<<delete_time<<" s"<<RESET<<"\n";
}