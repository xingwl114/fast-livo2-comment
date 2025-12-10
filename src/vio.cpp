/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "vio.h"

VIOManager::VIOManager()
{
  // downSizeFilter.setLeafSize(0.2, 0.2, 0.2);
}

VIOManager::~VIOManager()
{
  delete visual_submap;
  for (auto &pair : warp_map)
    delete pair.second;
  warp_map.clear();
  // for (auto &pair : feat_map)
  //   delete pair.second;
  feat_map.clear();
  feat_map_lookup_.clear();
}

void VIOManager::setImuToLidarExtrinsic(const V3D &transl, const M3D &rot)
{
  Pli = -rot.transpose() * transl;
  Rli = rot.transpose();
}

void VIOManager::setLidarToCameraExtrinsic(vector<double> &R, vector<double> &P)
{
  Rcl << MAT_FROM_ARRAY(R);
  Pcl << VEC_FROM_ARRAY(P);
}

void VIOManager::initializeVIO()
{
  visual_submap = new SubSparseMap;

  fx = cam->fx();
  fy = cam->fy();
  cx = cam->cx();
  cy = cam->cy();
  image_resize_factor = cam->scale();

  printf("intrinsic: %.6lf, %.6lf, %.6lf, %.6lf\n", fx, fy, cx, cy);

  width = cam->width();
  height = cam->height();

  printf("width: %d, height: %d, scale: %f\n", width, height, image_resize_factor);
  Rci = Rcl * Rli;
  Pci = Rcl * Pli + Pcl;

  V3D Pic;
  M3D tmp;
  Jdphi_dR = Rci;
  Pic = -Rci.transpose() * Pci;
  tmp << SKEW_SYM_MATRX(Pic);
  Jdp_dR = -Rci * tmp;

  if (grid_size > 10)
  {
    grid_n_width = ceil(static_cast<double>(width / grid_size));
    grid_n_height = ceil(static_cast<double>(height / grid_size));
  }
  else
  {
    grid_size = static_cast<int>(height / grid_n_height);
    grid_n_height = ceil(static_cast<double>(height / grid_size));
    grid_n_width = ceil(static_cast<double>(width / grid_size));
  }
  length = grid_n_width * grid_n_height;

  if (raycast_en)
  {
    // cv::Mat img_test = cv::Mat::zeros(height, width, CV_8UC1);
    // uchar* it = (uchar*)img_test.data;

    border_flag.resize(length, 0);

    std::vector<std::vector<V3D>>().swap(rays_with_sample_points);
    rays_with_sample_points.reserve(length);
    printf("grid_size: %d, grid_n_height: %d, grid_n_width: %d, length: %d\n", grid_size, grid_n_height, grid_n_width, length);

    float d_min = 0.1;
    float d_max = 3.0;
    float step = 0.2;
    for (int grid_row = 1; grid_row <= grid_n_height; grid_row++)
    {
      for (int grid_col = 1; grid_col <= grid_n_width; grid_col++)
      {
        std::vector<V3D> SamplePointsEachGrid;
        int index = (grid_row - 1) * grid_n_width + grid_col - 1;

        if (grid_row == 1 || grid_col == 1 || grid_row == grid_n_height || grid_col == grid_n_width)
          border_flag[index] = 1;

        int u = grid_size / 2 + (grid_col - 1) * grid_size;
        int v = grid_size / 2 + (grid_row - 1) * grid_size;
        // it[ u + v * width ] = 255;
        for (float d_temp = d_min; d_temp <= d_max; d_temp += step)
        {
          V3D xyz;
          xyz = cam->cam2world(u, v);
          xyz *= d_temp / xyz[2];
          // xyz[0] = (u - cx) / fx * d_temp;
          // xyz[1] = (v - cy) / fy * d_temp;
          // xyz[2] = d_temp;
          SamplePointsEachGrid.push_back(xyz);
        }
        rays_with_sample_points.push_back(SamplePointsEachGrid);
      }
    }
    // printf("rays_with_sample_points: %d, RaysWithSamplePointsCapacity: %d,
    // rays_with_sample_points[0].capacity(): %d, rays_with_sample_points[0]: %d\n",
    // rays_with_sample_points.size(), rays_with_sample_points.capacity(),
    // rays_with_sample_points[0].capacity(), rays_with_sample_points[0].size()); for
    // (const auto & it : rays_with_sample_points[0]) cout << it.transpose() << endl;
    // cv::imshow("img_test", img_test);
    // cv::waitKey(1);
  }

  if (colmap_output_en)
  {
    pinhole_cam = dynamic_cast<vk::PinholeCamera *>(cam);
    fout_colmap.open(DEBUG_FILE_DIR("Colmap/sparse/0/images.txt"), ios::out);
    fout_colmap << "# Image list with two lines of data per image:\n";
    fout_colmap << "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n";
    fout_colmap << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n";
    fout_camera.open(DEBUG_FILE_DIR("Colmap/sparse/0/cameras.txt"), ios::out);
    fout_camera << "# Camera list with one line of data per camera:\n";
    fout_camera << "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n";
    fout_camera << "1 PINHOLE " << width << " " << height << " "
                << std::fixed << std::setprecision(6) // 控制浮点数精度为10位
                << fx << " " << fy << " "
                << cx << " " << cy << std::endl;
    fout_camera.close();
  }
  grid_num.resize(length);
  map_index.resize(length);
  map_dist.resize(length);
  update_flag.resize(length);
  scan_value.resize(length);

  patch_size_total = patch_size * patch_size;
  patch_size_half = static_cast<int>(patch_size / 2);
  patch_buffer.resize(patch_size_total);
  warp_len = patch_size_total * patch_pyrimid_level;
  border = (patch_size_half + 1) * (1 << patch_pyrimid_level);

  retrieve_voxel_points.reserve(length);
  append_voxel_points.reserve(length);

  sub_feat_map.clear();
}

void VIOManager::resetGrid()
{
  fill(grid_num.begin(), grid_num.end(), TYPE_UNKNOWN);
  fill(map_index.begin(), map_index.end(), 0);
  fill(map_dist.begin(), map_dist.end(), 10000.0f);
  fill(update_flag.begin(), update_flag.end(), 0);
  fill(scan_value.begin(), scan_value.end(), 0.0f);

  retrieve_voxel_points.clear();
  retrieve_voxel_points.resize(length);

  append_voxel_points.clear();
  append_voxel_points.resize(length);

  total_points = 0;
}

// void VIOManager::resetRvizDisplay()
// {
// sub_map_ray.clear();
// sub_map_ray_fov.clear();
// visual_sub_map_cur.clear();
// visual_converged_point.clear();
// map_cur_frame.clear();
// sample_points.clear();
// }

void VIOManager::computeProjectionJacobian(V3D p, MD(2, 3) & J)
{
  const double x = p[0];
  const double y = p[1];
  const double z_inv = 1. / p[2];
  const double z_inv_2 = z_inv * z_inv;
  // 第一行：像素u坐标对3D点(x, y, z)的偏导数 ∂u/∂x, ∂u/∂y, ∂u/∂z
  J(0, 0) = fx * z_inv;        // ∂u/∂x = fx * (1/z) = fx * z_inv（由u=fx*x/z推导）
  J(0, 1) = 0.0;               // ∂u/∂y = 0（u坐标与3D点y分量无关，投影模型中无y项）
  J(0, 2) = -fx * x * z_inv_2; // ∂u/∂z = fx * x * (-1/z²) = -fx*x*z_inv²（由u=fx*x/z求导推导）
  // 第二行：像素v坐标对3D点(x, y, z)的偏导数 ∂v/∂x, ∂v/∂y, ∂v/∂z
  J(1, 0) = 0.0;               // ∂v/∂x = 0（v坐标与3D点x分量无关，投影模型中无x项）
  J(1, 1) = fy * z_inv;        // ∂v/∂y = fy * (1/z) = fy * z_inv（由v=fy*y/z推导）
  J(1, 2) = -fy * y * z_inv_2; // ∂v/∂z = fy * y * (-1/z²) = -fy*y*z_inv²（由v=fy*y/z求导推导）
}

void VIOManager::getImagePatch(cv::Mat img, V2D pc, float *patch_tmp, int level)
{
  const float u_ref = pc[0];
  const float v_ref = pc[1];
  const int scale = (1 << level);
  const int u_ref_i = floorf(pc[0] / scale) * scale;
  const int v_ref_i = floorf(pc[1] / scale) * scale;
  const float subpix_u_ref = (u_ref - u_ref_i) / scale;
  const float subpix_v_ref = (v_ref - v_ref_i) / scale;
  const float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
  const float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
  const float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
  const float w_ref_br = subpix_u_ref * subpix_v_ref;
  for (int x = 0; x < patch_size; x++)
  {
    uint8_t *img_ptr = (uint8_t *)img.data + (v_ref_i - patch_size_half * scale + x * scale) * width + (u_ref_i - patch_size_half * scale);
    for (int y = 0; y < patch_size; y++, img_ptr += scale)
    {
      patch_tmp[patch_size_total * level + x * patch_size + y] =
          w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[scale] + w_ref_bl * img_ptr[scale * width] + w_ref_br * img_ptr[scale * width + scale];
    }
  }
}

// void VIOManager::insertPointIntoVoxelMap(std::shared_ptr<VisualPoint>pt_new)
// {
//   V3D pt_w(pt_new->pos_[0], pt_new->pos_[1], pt_new->pos_[2]);
//   double voxel_size = 0.5;
//   float loc_xyz[3];
//   for (int j = 0; j < 3; j++)
//   {
//     loc_xyz[j] = pt_w[j] / voxel_size;
//     if (loc_xyz[j] < 0)
//     {
//       loc_xyz[j] -= 1.0;
//     }
//   }
//   VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
//   auto iter = feat_map.find(position);
//   if (iter != feat_map.end())
//   {
//     // A. 如果该体素已经存在（之前有其他点落在这个格子里）
//     // 直接将新点加入到该体素的点列表中
//     iter->second->voxel_points.push_back(pt_new);
//     iter->second->count++;
//   }
//   else
//   {
//     // B. 如果该体素不存在（这是一个新的空间区域）
//     // 创建一个新的体素容器对象 (VOXEL_POINTS)
//     std::shared_ptr<VOXEL_POINTS>ot = new VOXEL_POINTS(0);
//     ot->voxel_points.push_back(pt_new);
//     feat_map[position] = ot;
//   }
// }

void VIOManager::insertPointIntoVoxelMap(std::shared_ptr<VisualPoint> pt_new)
{
  // 1. 计算体素位置 (与原代码相同)
  V3D pt_w(pt_new->pos_[0], pt_new->pos_[1], pt_new->pos_[2]);
  double voxel_size = 0.5;
  float loc_xyz[3];
  for (int j = 0; j < 3; j++)
  {
    loc_xyz[j] = pt_w[j] / voxel_size;
    if (loc_xyz[j] < 0)
    {
      loc_xyz[j] -= 1.0;
    }
  }
  VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
  // 在新的查找表 feat_map_lookup_ 中查找
  auto iter = feat_map_lookup_.find(position);
  if (iter != feat_map_lookup_.end())
  {
    // ----------------------------------------------------
    // A. LRU 命中：体素已存在 (O(1)操作)
    // ----------------------------------------------------
    // A1. LRU 提升：将该体素移动到链表头部 (最近访问)
    // iter->second 是 list 节点的迭代器
    feat_map.splice(feat_map.begin(), feat_map, iter->second);
    // A2. 获取体素指针并更新内容
    VOXEL_POINTS *voxel = iter->second->second.get();
    voxel->voxel_points.push_back(pt_new);
    voxel->count++;
  }
  else
  {
    // ----------------------------------------------------
    // B. LRU 缺失：体素不存在
    // ----------------------------------------------------
    // B1. 创建新的体素容器对象
    std::unique_ptr<VOXEL_POINTS> ot = std::make_unique<VOXEL_POINTS>(0);
    ot->voxel_points.push_back(pt_new);
    ot->count = 1;
    // B2. 插入到 LRU 链表头部
    feat_map.emplace_front(position, std::move(ot));
    // B3. 更新查找表：将位置映射到新的链表节点迭代器
    feat_map_lookup_[position] = feat_map.begin();
    // ----------------------------------------------------
    // C. 淘汰策略：检查是否超出上限
    // ----------------------------------------------------
    if (feat_map.size() > MAX_VOXEL_NUM)
    {
      // C1. 获取最久未使用的体素 (链表尾部)
      auto old_it = std::prev(feat_map.end());
      VOXEL_LOCATION old_pos = old_it->first;
      // a) 从查找表中删除记录
      feat_map_lookup_.erase(old_pos);
      // c) 从链表中移除尾部节点
      feat_map.pop_back();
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

void VIOManager::getWarpMatrixAffineHomography(const vk::AbstractCamera &cam, const V2D &px_ref, const V3D &xyz_ref, const V3D &normal_ref,
                                               const SE3 &T_cur_ref, const int level_ref, Matrix2d &A_cur_ref)
{
  // create homography matrix
  const V3D t = T_cur_ref.inverse().translation();
  const Eigen::Matrix3d H_cur_ref =
      T_cur_ref.rotation_matrix() * (normal_ref.dot(xyz_ref) * Eigen::Matrix3d::Identity() - t * normal_ref.transpose());
  // Compute affine warp matrix A_ref_cur using homography projection
  const int kHalfPatchSize = 4;
  V3D f_du_ref(cam.cam2world(px_ref + Eigen::Vector2d(kHalfPatchSize, 0) * (1 << level_ref)));
  V3D f_dv_ref(cam.cam2world(px_ref + Eigen::Vector2d(0, kHalfPatchSize) * (1 << level_ref)));
  //   f_du_ref = f_du_ref/f_du_ref[2];
  //   f_dv_ref = f_dv_ref/f_dv_ref[2];
  const V3D f_cur(H_cur_ref * xyz_ref);
  const V3D f_du_cur = H_cur_ref * f_du_ref;
  const V3D f_dv_cur = H_cur_ref * f_dv_ref;
  V2D px_cur(cam.world2cam(f_cur));
  V2D px_du_cur(cam.world2cam(f_du_cur));
  V2D px_dv_cur(cam.world2cam(f_dv_cur));
  A_cur_ref.col(0) = (px_du_cur - px_cur) / kHalfPatchSize;
  A_cur_ref.col(1) = (px_dv_cur - px_cur) / kHalfPatchSize;
}

void VIOManager::getWarpMatrixAffine(const vk::AbstractCamera &cam, const Vector2d &px_ref, const Vector3d &f_ref, const double depth_ref,
                                     const SE3 &T_cur_ref, const int level_ref, const int pyramid_level, const int halfpatch_size,
                                     Matrix2d &A_cur_ref)
{
  // Compute affine warp matrix A_ref_cur
  const Vector3d xyz_ref(f_ref * depth_ref);
  Vector3d xyz_du_ref(cam.cam2world(px_ref + Vector2d(halfpatch_size, 0) * (1 << level_ref) * (1 << pyramid_level)));
  Vector3d xyz_dv_ref(cam.cam2world(px_ref + Vector2d(0, halfpatch_size) * (1 << level_ref) * (1 << pyramid_level)));
  xyz_du_ref *= xyz_ref[2] / xyz_du_ref[2];
  xyz_dv_ref *= xyz_ref[2] / xyz_dv_ref[2];
  const Vector2d px_cur(cam.world2cam(T_cur_ref * (xyz_ref)));
  const Vector2d px_du(cam.world2cam(T_cur_ref * (xyz_du_ref)));
  const Vector2d px_dv(cam.world2cam(T_cur_ref * (xyz_dv_ref)));
  A_cur_ref.col(0) = (px_du - px_cur) / halfpatch_size;
  A_cur_ref.col(1) = (px_dv - px_cur) / halfpatch_size;
}

void VIOManager::warpAffine(const Matrix2d &A_cur_ref, const cv::Mat &img_ref, const Vector2d &px_ref, const int level_ref, const int search_level,
                            const int pyramid_level, const int halfpatch_size, float *patch)
{
  const int patch_size = halfpatch_size * 2;
  const Matrix2f A_ref_cur = A_cur_ref.inverse().cast<float>();
  if (isnan(A_ref_cur(0, 0)))
  {
    printf("Affine warp is NaN, probably camera has no translation\n"); // TODO
    return;
  }

  float *patch_ptr = patch;
  for (int y = 0; y < patch_size; ++y)
  {
    for (int x = 0; x < patch_size; ++x) //, ++patch_ptr)
    {
      Vector2f px_patch(x - halfpatch_size, y - halfpatch_size);
      px_patch *= (1 << search_level);
      px_patch *= (1 << pyramid_level);
      const Vector2f px(A_ref_cur * px_patch + px_ref.cast<float>());
      if (px[0] < 0 || px[1] < 0 || px[0] >= img_ref.cols - 1 || px[1] >= img_ref.rows - 1)
        patch_ptr[patch_size_total * pyramid_level + y * patch_size + x] = 0;
      else
        patch_ptr[patch_size_total * pyramid_level + y * patch_size + x] = (float)vk::interpolateMat_8u(img_ref, px[0], px[1]);
    }
  }
}

int VIOManager::getBestSearchLevel(const Matrix2d &A_cur_ref, const int max_level)
{
  // Compute patch level in other image
  // 根据图像块（Patch）的形变程度，自动选择最佳的图像金字塔层级进行特征匹配
  int search_level = 0;
  // 矩阵的行列式代表 面积的缩放倍率
  double D = A_cur_ref.determinant();
  // 循环升层逻辑:如果当前D > 3.0，说明物体在当前帧画面中被放大了接近4倍，去高一层的金字塔图像大小变成0.25倍
  while (D > 3.0 && search_level < max_level)
  {
    search_level += 1;
    D *= 0.25;
  }
  return search_level;
}

double VIOManager::calculateNCC(float *ref_patch, float *cur_patch, int patch_size)
{
  double sum_ref = std::accumulate(ref_patch, ref_patch + patch_size, 0.0);
  double mean_ref = sum_ref / patch_size;

  double sum_cur = std::accumulate(cur_patch, cur_patch + patch_size, 0.0);
  double mean_curr = sum_cur / patch_size;

  double numerator = 0, demoniator1 = 0, demoniator2 = 0;
  for (int i = 0; i < patch_size; i++)
  {
    double n = (ref_patch[i] - mean_ref) * (cur_patch[i] - mean_curr);
    numerator += n;
    demoniator1 += (ref_patch[i] - mean_ref) * (ref_patch[i] - mean_ref);
    demoniator2 += (cur_patch[i] - mean_curr) * (cur_patch[i] - mean_curr);
  }
  return numerator / sqrt(demoniator1 * demoniator2 + 1e-10);
}

void VIOManager::retrieveFromVisualSparseMap(cv::Mat img, vector<pointWithVar> &pg, const VoxelMapType &plane_map, const VoxelMapLookUpType &plane_map_lookup)
{
  if (feat_map.size() <= 0)
    return;
  double ts0 = omp_get_wtime();

  // pg_down->reserve(feat_map.size());
  // downSizeFilter.setInputCloud(pg);
  // downSizeFilter.filter(*pg_down);

  // resetRvizDisplay();
  visual_submap->reset();

  // Controls whether to include the visual submap from the previous frame.
  sub_feat_map.clear();

  float voxel_size = 0.5;

  if (!normal_en)
    warp_map.clear();

  cv::Mat depth_img = cv::Mat::zeros(height, width, CV_32FC1);
  float *it = (float *)depth_img.data;

  // float it[height * width] = {0.0};

  // double t_insert, t_depth, t_position;
  // t_insert=t_depth=t_position=0;

  int loc_xyz[3];

  // printf("A0. initial depthmap: %.6lf \n", omp_get_wtime() - ts0);
  // double ts1 = omp_get_wtime();

  // printf("pg size: %zu \n", pg.size());
  // 1 构建当前帧的深度图
  for (int i = 0; i < pg.size(); i++)
  {
    // double t0 = omp_get_wtime();

    V3D pt_w = pg[i].point_w;
    // 计算体素坐标
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = floor(pt_w[j] / voxel_size);
      if (loc_xyz[j] < 0)
      {
        loc_xyz[j] -= 1.0;
      }
    }
    VOXEL_LOCATION position(loc_xyz[0], loc_xyz[1], loc_xyz[2]);

    // t_position += omp_get_wtime()-t0;
    // double t1 = omp_get_wtime();

    auto iter = sub_feat_map.find(position);
    if (iter == sub_feat_map.end())
    {
      sub_feat_map[position] = 0;
    }
    else
    {
      iter->second = 0;
    }

    // t_insert += omp_get_wtime()-t1;
    // double t2 = omp_get_wtime();
    // 转换到相机坐标系：pw->pc
    V3D pt_c(new_frame_->w2f(pt_w));
    // 深度大于0
    if (pt_c[2] > 0)
    {
      V2D px;
      // px[0] = fx * pt_c[0]/pt_c[2] + cx;
      // px[1] = fy * pt_c[1]/pt_c[2]+ cy;
      // 转换到图像坐标系
      px = new_frame_->cam_->world2cam(pt_c);
      // 判断是否在图像范围内
      if (new_frame_->cam_->isInFrame(px.cast<int>(), border))
      {
        // cv::circle(img_cp, cv::Point2f(px[0], px[1]), 3, cv::Scalar(0, 0, 255), -1, 8);
        // 对应的像素深度赋值
        float depth = pt_c[2];
        int col = int(px[0]);
        int row = int(px[1]);
        it[width * row + col] = depth;
      }
    }
    // t_depth += omp_get_wtime()-t2;
  }

  // imshow("depth_img", depth_img);
  // printf("A1: %.6lf \n", omp_get_wtime() - ts1);
  // printf("A11. calculate pt position: %.6lf \n", t_position);
  // printf("A12. sub_postion.insert(position): %.6lf \n", t_insert);
  // printf("A13. generate depth map: %.6lf \n", t_depth);
  // printf("A. projection: %.6lf \n", omp_get_wtime() - ts0);

  // double t1 = omp_get_wtime();
  vector<VOXEL_LOCATION> DeleteKeyList;
  // 从当前活跃地图中检索出能被当前帧看到的质量好的点，投影到2D网络，为后续的特征跟踪做准备
  // 遍历所有体素
  for (auto &iter : sub_feat_map)
  {
    VOXEL_LOCATION position = iter.first;

    // double t4 = omp_get_wtime();
    auto corre_voxel = feat_map_lookup_.find(position);
    // double t5 = omp_get_wtime();

    if (corre_voxel != feat_map_lookup_.end())
    {
      // LRU 提升：将该体素移动到链表头部 (最近访问)
      feat_map.splice(feat_map.begin(), feat_map, corre_voxel->second);

      bool voxel_in_fov = false;
      std::vector<std::shared_ptr<VisualPoint>> &voxel_points = corre_voxel->second->second->voxel_points;
      int voxel_num = voxel_points.size();
      // 遍历体素内所有点
      for (int i = 0; i < voxel_num; i++)
      {
        std::shared_ptr<VisualPoint> pt = voxel_points[i];
        // A. 存在性检查
        if (pt == nullptr)
          continue;
        if (pt->obs_.size() == 0)
          continue;
        // B. 深度检查
        V3D norm_vec(new_frame_->T_f_w_.rotation_matrix() * pt->normal_);
        V3D dir(new_frame_->T_f_w_ * pt->pos_);
        if (dir[2] < 0)
          continue;
        // dir.normalize();
        // if (dir.dot(norm_vec) <= 0.17) continue; // 0.34 70 degree  0.17 80 degree 0.08 85 degree
        // C. 视场角检查 (在图像内?)
        V2D pc(new_frame_->w2c(pt->pos_));
        if (new_frame_->cam_->isInFrame(pc.cast<int>(), border))
        {
          // cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 3, cv::Scalar(0, 255, 255), -1, 8);
          voxel_in_fov = true;
          int index = static_cast<int>(pc[1] / grid_size) * grid_n_width + static_cast<int>(pc[0] / grid_size);
          grid_num[index] = TYPE_MAP; // 标记该网格被地图点占据
          Vector3d obs_vec(new_frame_->pos() - pt->pos_);
          float cur_dist = obs_vec.norm(); // 计算点到相机的距离
          if (cur_dist <= map_dist[index]) // 谁近选谁 (Z-Buffer 逻辑)
          {
            map_dist[index] = cur_dist;
            retrieve_voxel_points[index] = pt;
          }
        }
      }
      if (!voxel_in_fov)
      {
        DeleteKeyList.push_back(position);
      }
    }
  }

  // RayCasting Module
  // 3 光线投影筛选：未用到
  if (raycast_en)
  {
    for (int i = 0; i < length; i++)
    {
      if (grid_num[i] == TYPE_MAP || border_flag[i] == 1)
        continue;

      // int row = static_cast<int>(i / grid_n_width) * grid_size + grid_size /
      // 2; int col = (i - static_cast<int>(i / grid_n_width) * grid_n_width) *
      // grid_size + grid_size / 2;

      // cv::circle(img_cp, cv::Point2f(col, row), 3, cv::Scalar(255, 255, 0),
      // -1, 8);

      // vector<V3D> sample_points_temp;
      // bool add_sample = false;

      for (const auto &it : rays_with_sample_points[i])
      {
        V3D sample_point_w = new_frame_->f2w(it);
        // sample_points_temp.push_back(sample_point_w);

        for (int j = 0; j < 3; j++)
        {
          loc_xyz[j] = floor(sample_point_w[j] / voxel_size);
          if (loc_xyz[j] < 0)
          {
            loc_xyz[j] -= 1.0;
          }
        }

        VOXEL_LOCATION sample_pos(loc_xyz[0], loc_xyz[1], loc_xyz[2]);

        auto corre_sub_feat_map = sub_feat_map.find(sample_pos);
        if (corre_sub_feat_map != sub_feat_map.end())
          break;

        auto corre_feat_map = feat_map_lookup_.find(sample_pos);
        if (corre_feat_map != feat_map_lookup_.end())
        {
          // LRU 提升：将该体素移动到链表头部 (最近访问)
          feat_map.splice(feat_map.begin(), feat_map, corre_feat_map->second);

          bool voxel_in_fov = false;

          std::vector<std::shared_ptr<VisualPoint>> &voxel_points = corre_feat_map->second->second->voxel_points;
          int voxel_num = voxel_points.size();
          if (voxel_num == 0)
            continue;

          for (int j = 0; j < voxel_num; j++)
          {
            std::shared_ptr<VisualPoint> pt = voxel_points[j];

            if (pt == nullptr)
              continue;
            if (pt->obs_.size() == 0)
              continue;

            // sub_map_ray.push_back(pt); // cloud_visual_sub_map
            // add_sample = true;

            V3D norm_vec(new_frame_->T_f_w_.rotation_matrix() * pt->normal_);
            V3D dir(new_frame_->T_f_w_ * pt->pos_);
            if (dir[2] < 0)
              continue;
            dir.normalize();
            // if (dir.dot(norm_vec) <= 0.17) continue; // 0.34 70 degree 0.17 80 degree 0.08 85 degree

            V2D pc(new_frame_->w2c(pt->pos_));

            if (new_frame_->cam_->isInFrame(pc.cast<int>(), border))
            {
              // cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 3, cv::Scalar(255, 255, 0), -1, 8);
              // sub_map_ray_fov.push_back(pt);

              voxel_in_fov = true;
              int index = static_cast<int>(pc[1] / grid_size) * grid_n_width + static_cast<int>(pc[0] / grid_size);
              grid_num[index] = TYPE_MAP;
              Vector3d obs_vec(new_frame_->pos() - pt->pos_);

              float cur_dist = obs_vec.norm();

              if (cur_dist <= map_dist[index])
              {
                map_dist[index] = cur_dist;
                retrieve_voxel_points[index] = pt;
              }
            }
          }

          if (voxel_in_fov)
            sub_feat_map[sample_pos] = 0;
          break;
        }
        else
        {
          VOXEL_LOCATION sample_pos(loc_xyz[0], loc_xyz[1], loc_xyz[2]);
          auto iter = plane_map_lookup.find(sample_pos);
          if (iter != plane_map_lookup.end())
          {
            VoxelOctoTree *current_octo;
            current_octo = iter->second->second->find_correspond(sample_point_w);
            if (current_octo->plane_ptr_->is_plane_)
            {
              pointWithVar plane_center;
              VoxelPlane &plane = *current_octo->plane_ptr_;
              plane_center.point_w = plane.center_;
              plane_center.normal = plane.normal_;
              visual_submap->add_from_voxel_map.push_back(plane_center);
              break;
            }
          }
        }
      }
      // if(add_sample) sample_points.push_back(sample_points_temp);
    }
  }

  for (auto &key : DeleteKeyList)
  {
    sub_feat_map.erase(key);
  }

  // double t2 = omp_get_wtime();

  // cout<<"B. feat_map.find: "<<t2-t1<<endl;

  // double t_2, t_3, t_4, t_5;
  // t_2=t_3=t_4=t_5=0;
  // 4 精细筛选：遍历每个图像栅格
  for (int i = 0; i < length; i++)
  {
    // 检查这个格子有没有被占
    if (grid_num[i] == TYPE_MAP)
    {
      // double t_1 = omp_get_wtime();

      std::shared_ptr<VisualPoint> pt = retrieve_voxel_points[i];
      // visual_sub_map_cur.push_back(pt); // before

      V2D pc(new_frame_->w2c(pt->pos_));

      // cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 3, cv::Scalar(0, 0, 255), -1, 8); // Green Sparse Align tracked

      V3D pt_cam(new_frame_->w2f(pt->pos_));
      bool depth_continous = false;
      // 遍历周围像素获取深度，分析深度是否连续
      for (int u = -patch_size_half; u <= patch_size_half; u++)
      {
        for (int v = -patch_size_half; v <= patch_size_half; v++)
        {
          if (u == 0 && v == 0)
            continue;

          float depth = it[width * (v + int(pc[1])) + u + int(pc[0])];

          if (depth == 0.)
            continue;

          double delta_dist = abs(pt_cam[2] - depth);
          if (delta_dist > 0.5)
          {
            depth_continous = true;
            break;
          }
        }
        if (depth_continous)
          break;
      }
      // 如果深度不连续，跳过该点
      if (depth_continous)
        continue;

      // t_2 += omp_get_wtime() - t_1;

      // t_1 = omp_get_wtime();
      Feature *ref_ftr;
      std::vector<float> patch_wrap(warp_len);

      int search_level;
      Matrix2d A_cur_ref_zero;

      if (!pt->is_normal_initialized_)
        continue;
      if (normal_en)
      {
        float phtometric_errors_min = std::numeric_limits<float>::max();
        // 选取最佳参考块：只有一次观测
        if (pt->obs_.size() == 1)
        {
          ref_ftr = *pt->obs_.begin();
          pt->ref_patch = ref_ftr;
          pt->has_ref_patch_ = true;
        }
        else if (!pt->has_ref_patch_)
        {
          // 选取最佳参考帧：多次观测
          for (auto it = pt->obs_.begin(), ite = pt->obs_.end(); it != ite; ++it)
          {
            Feature *ref_patch_temp = *it;
            float *patch_temp = ref_patch_temp->patch_;
            float phtometric_errors = 0.0;
            int count = 0;
            // 遍历所有历史观测
            for (auto itm = pt->obs_.begin(), itme = pt->obs_.end(); itm != itme; ++itm)
            {
              if ((*itm)->id_ == ref_patch_temp->id_)
                continue;
              float *patch_cache = (*itm)->patch_;
              // 计算图像块两两之间的光度误差
              for (int ind = 0; ind < patch_size_total; ind++)
              {
                phtometric_errors += (patch_temp[ind] - patch_cache[ind]) * (patch_temp[ind] - patch_cache[ind]);
              }
              count++;
            }
            phtometric_errors = phtometric_errors / count;
            // 选择平均光度误差最小的作为参考帧
            if (phtometric_errors < phtometric_errors_min)
            {
              phtometric_errors_min = phtometric_errors;
              ref_ftr = ref_patch_temp;
            }
          }
          pt->ref_patch = ref_ftr;
          pt->has_ref_patch_ = true;
        }
        else
        {
          ref_ftr = pt->ref_patch;
        }
      }
      else
      {
        if (!pt->getCloseViewObs(new_frame_->pos(), ref_ftr, pc))
          continue;
      }

      if (normal_en)
      {
        // 1. 计算参考帧下的法向量
        V3D norm_vec = (ref_ftr->T_f_w_.rotation_matrix() * pt->normal_).normalized();
        // 2. 计算参考帧下的 3D 点坐标
        V3D pf(ref_ftr->T_f_w_ * pt->pos_);
        // V3D pf_norm = pf.normalized();

        // double cos_theta = norm_vec.dot(pf_norm);
        // if(cos_theta < 0) norm_vec = -norm_vec;
        // if (abs(cos_theta) < 0.08) continue; // 0.5 60 degree 0.34 70 degree 0.17 80 degree 0.08 85 degree
        // 计算相对位姿
        SE3 T_cur_ref = new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse();
        // 计算单应性仿射变换矩阵
        /**cam: 相机内参。
         * ref_ftr->px_: 参考帧上的像素坐标（Patch 中心）。
         * pf: 参考帧下的 3D 点坐标（提供了深度信息）。
         * norm_vec: 参考帧下的法向量（提供了平面朝向信息）。
         * T_cur_ref: 两帧之间的相对运动。**/
        getWarpMatrixAffineHomography(*cam, ref_ftr->px_, pf, norm_vec, T_cur_ref, 0, A_cur_ref_zero);
        // 确定最佳搜索层级
        search_level = getBestSearchLevel(A_cur_ref_zero, 2);
      }
      else
      {
        auto iter_warp = warp_map.find(ref_ftr->id_);
        if (iter_warp != warp_map.end())
        {
          search_level = iter_warp->second->search_level;
          A_cur_ref_zero = iter_warp->second->A_cur_ref;
        }
        else
        {
          getWarpMatrixAffine(*cam, ref_ftr->px_, ref_ftr->f_, (ref_ftr->pos() - pt->pos_).norm(), new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse(),
                              ref_ftr->level_, 0, patch_size_half, A_cur_ref_zero);

          search_level = getBestSearchLevel(A_cur_ref_zero, 2);

          Warp *ot = new Warp(search_level, A_cur_ref_zero);
          warp_map[ref_ftr->id_] = ot;
        }
      }
      // t_4 += omp_get_wtime() - t_1;

      // t_1 = omp_get_wtime();
      // 仿射变换——“修图”:利用之前计算好的仿射变换矩阵，进行旋转、拉伸、错切等变换
      for (int pyramid_level = 0; pyramid_level <= patch_pyrimid_level - 1; pyramid_level++)
      {
        warpAffine(A_cur_ref_zero, ref_ftr->img_, ref_ftr->px_, ref_ftr->level_, search_level, pyramid_level, patch_size_half, patch_wrap.data());
      }
      // 在当前帧图像 img 的预测位置 pc 处，直接扣取原始像素值，目的：获取观测值
      getImagePatch(img, pc, patch_buffer.data(), 0);
      // 计算光度误差
      float error = 0.0;
      for (int ind = 0; ind < patch_size_total; ind++)
      {
        error += (ref_ftr->inv_expo_time_ * patch_wrap[ind] - state->inv_expo_time * patch_buffer[ind]) *
                 (ref_ftr->inv_expo_time_ * patch_wrap[ind] - state->inv_expo_time * patch_buffer[ind]);
      }

      if (ncc_en)
      {
        double ncc = calculateNCC(patch_wrap.data(), patch_buffer.data(), patch_size_total);
        if (ncc < ncc_thre)
        {
          // grid_num[i] = TYPE_UNKNOWN;
          continue;
        }
      }

      if (error > outlier_threshold * patch_size_total)
        continue;

      // 光度误差太大，跳过
      visual_submap->voxel_points.push_back(pt);
      visual_submap->propa_errors.push_back(error);
      visual_submap->search_levels.push_back(search_level);
      visual_submap->errors.push_back(error);
      visual_submap->warp_patch.push_back(patch_wrap);
      visual_submap->inv_expo_list.push_back(ref_ftr->inv_expo_time_);

      // t_5 += omp_get_wtime() - t_1;
    }
  }
  total_points = visual_submap->voxel_points.size();

  // double t3 = omp_get_wtime();
  // cout<<"C. addSubSparseMap: "<<t3-t2<<endl;
  // cout<<"depthcontinuous: C1 "<<t_2<<" C2 "<<t_3<<" C3 "<<t_4<<" C4
  // "<<t_5<<endl;
  printf("[ VIO ] Retrieve %d points from visual sparse map\n", total_points);
}

void VIOManager::computeJacobianAndUpdateEKF(cv::Mat img)
{
  if (total_points == 0)
    return;

  compute_jacobian_time = update_ekf_time = 0.0;

  for (int level = patch_pyrimid_level - 1; level >= 0; level--)
  {
    if (inverse_composition_en)
    {
      has_ref_patch_cache = false;
      updateStateInverse(img, level); // 逆向组合算法
    }
    else
      updateState(img, level); // 前向组合算法
  }
  state->cov -= G * state->cov;
  updateFrameState(*state);
}

void VIOManager::generateVisualMapPoints(cv::Mat img, vector<pointWithVar> &pg)
{
  if (pg.size() <= 10)
    return;

  // double t0 = omp_get_wtime();
  // ==========================================
  // 第一阶段：遍历输入的点云候选集 (pg)，进行投影和网格筛选
  // ==========================================
  for (int i = 0; i < pg.size(); i++)
  {
    if (pg[i].normal == V3D(0, 0, 0))
      continue;

    V3D pt = pg[i].point_w;
    V2D pc(new_frame_->w2c(pt));

    if (new_frame_->cam_->isInFrame(pc.cast<int>(), border)) // 20px is the patch size in the matcher
    {
      int index = static_cast<int>(pc[1] / grid_size) * grid_n_width + static_cast<int>(pc[0] / grid_size);
      // 如果该网格还没有被“成熟的”地图点 (TYPE_MAP) 占据
      if (grid_num[index] != TYPE_MAP)
      {
        // 计算当前像素位置的 Shi-Tomasi 角点分数 (衡量纹理丰富度)
        float cur_value = vk::shiTomasiScore(img, pc[0], pc[1]);
        // if (cur_value < 5) continue;
        // 竞争机制：如果当前点的分数高于该网格内之前记录的点
        if (cur_value > scan_value[index])
        {
          // 更新该网格的最高分
          scan_value[index] = cur_value;
          // 将当前点存入候选数组，作为该网格目前的“最佳候选”
          append_voxel_points[index] = pg[i];
          // 标记该网格的状态为“有点云候选” (TYPE_POINTCLOUD)
          grid_num[index] = TYPE_POINTCLOUD;
        }
      }
    }
  }
  // ==========================================
  // 第二阶段：遍历视觉子图中缓存的候选点 (add_from_voxel_map)
  // 目的：不仅仅利用传入的pg，也利用系统缓存的其他来源点，再次进行网格竞争
  // ==========================================
  for (int j = 0; j < visual_submap->add_from_voxel_map.size(); j++)
  {
    V3D pt = visual_submap->add_from_voxel_map[j].point_w;
    V2D pc(new_frame_->w2c(pt));

    if (new_frame_->cam_->isInFrame(pc.cast<int>(), border)) // 20px is the patch size in the matcher
    {
      int index = static_cast<int>(pc[1] / grid_size) * grid_n_width + static_cast<int>(pc[0] / grid_size);

      if (grid_num[index] != TYPE_MAP)
      {
        float cur_value = vk::shiTomasiScore(img, pc[0], pc[1]);
        if (cur_value > scan_value[index])
        {
          scan_value[index] = cur_value;
          append_voxel_points[index] = visual_submap->add_from_voxel_map[j];
          grid_num[index] = TYPE_POINTCLOUD;
        }
      }
    }
  }

  // double t_b1 = omp_get_wtime() - t0;
  // t0 = omp_get_wtime();
  // ==========================================
  // 第三阶段：生成最终的视觉地图点
  // 遍历所有网格，将获胜的候选点转化为正式的 VisualPoint 对象
  // ==========================================
  int add = 0;
  for (int i = 0; i < length; i++)
  {
    // 如果该网格最终被标记为“有点云候选”
    if (grid_num[i] == TYPE_POINTCLOUD) // && (scan_value[i]>=50))
    {
      pointWithVar pt_var = append_voxel_points[i];
      V3D pt = pt_var.point_w;
      // 将世界系法向量变换到当前帧相机坐标系
      V3D norm_vec(new_frame_->T_f_w_.rotation_matrix() * pt_var.normal);
      // 将世界系点坐标变换到当前帧相机坐标系 (即从相机光心指向点的向量)
      V3D dir(new_frame_->T_f_w_ * pt);
      dir.normalize(); // 归一化方向向量
      // 计算视线方向与法向量的点积 (cos theta)
      double cos_theta = dir.dot(norm_vec);
      // if(std::fabs(cos_theta)<0.34) continue; // 70 degree
      V2D pc(new_frame_->w2c(pt));

      float *patch = new float[patch_size_total];
      // 从图像中提取以 pc 为中心的 patch，用于后续的光度误差跟踪
      getImagePatch(img, pc, patch, 0);

      std::shared_ptr<VisualPoint> pt_new = std::make_shared<VisualPoint>(pt);

      Vector3d f = cam->cam2world(pc);
      // 创建新的特征观测对象 (Feature)
      // 包含：关联的3D点、图像patch、像素坐标、轴承向量、当前帧位姿
      Feature *ftr_new = new Feature(pt_new, patch, pc, f, new_frame_->T_f_w_, 0);
      ftr_new->img_ = img;
      ftr_new->id_ = new_frame_->id_;
      ftr_new->inv_expo_time_ = state->inv_expo_time;
      // 将特征观测添加到3D点中 (建立关联)
      pt_new->addFrameRef(ftr_new);
      pt_new->covariance_ = pt_var.var;
      pt_new->is_normal_initialized_ = true;
      // 如果 cos_theta < 0，说明法向量与视线夹角 > 90度 (面对面)，取反
      if (cos_theta < 0)
      {
        pt_new->normal_ = -pt_var.normal;
      }
      else
      {
        pt_new->normal_ = pt_var.normal;
      }

      pt_new->previous_normal_ = pt_new->normal_;
      // 将新生成的点插入到全局体素地图 (Voxel Map) 中进行管理
      insertPointIntoVoxelMap(pt_new);
      add += 1;
      // map_cur_frame.push_back(pt_new);
    }
  }

  // double t_b2 = omp_get_wtime() - t0;

  printf("[ VIO ] Append %d new visual map points\n", add);
  // printf("pg.size: %d \n", pg.size());
  // printf("B1. : %.6lf \n", t_b1);
  // printf("B2. : %.6lf \n", t_b2);
}

void VIOManager::updateVisualMapPoints(cv::Mat img)
{
  if (total_points == 0)
    return;

  int update_num = 0;
  SE3 pose_cur = new_frame_->T_f_w_;
  // 遍历当前视觉子图中的所有点
  for (int i = 0; i < total_points; i++)
  {
    std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i];
    if (pt == nullptr)
      continue;
    if (pt->is_converged_)
    {
      // 如果该点已经“收敛”（is_converged_ 为 true），说明该点的 3D 位置已经非常准确
      // 不需要再添加新的观测来优化它了，为了节省内存，删除非参考帧的补丁特征
      pt->deleteNonRefPatchFeatures();
      continue;
    }

    V2D pc(new_frame_->w2c(pt->pos_));
    bool add_flag = false;
    // 分配内存准备提取当前图像块 patch
    float *patch_temp = new float[patch_size_total];
    getImagePatch(img, pc, patch_temp, 0);
    // TODO: condition: distance and view_angle
    // Step 1: time
    // 获取该点上一次记录的观测特征 (last_feature)
    Feature *last_feature = pt->obs_.back();
    // if(new_frame_->id_ >= last_feature->id_ + 10) add_flag = true; // 10

    // Step 2: delta_pose
    // 这种策略是为了保证观测之间有足够的视差 (Parallax)
    SE3 pose_ref = last_feature->T_f_w_;
    SE3 delta_pose = pose_ref * pose_cur.inverse();
    double delta_p = delta_pose.translation().norm();
    double delta_theta = (delta_pose.rotation_matrix().trace() > 3.0 - 1e-6) ? 0.0 : std::acos(0.5 * (delta_pose.rotation_matrix().trace() - 1));
    // 阈值判断：如果位移 > 0.5米 或者 旋转 > 0.3弧度 (~17度)，认为视角变化显著，需要记录
    if (delta_p > 0.5 || delta_theta > 0.3)
      add_flag = true; // 0.5 || 0.3

    // Step 3: pixel distance
    // 检查点在图像平面上跑了多远
    Vector2d last_px = last_feature->px_;
    double pixel_dist = (pc - last_px).norm();
    // 如果像素移动超过 40 像素，说明视差较大或物体移动显著，需要记录
    if (pixel_dist > 40)
      add_flag = true;

    // Maintain the size of 3D point observation features.
    // 如果该点关联的观测特征数量超过 30 个，需要删除最没用的那个，防止内存无限增长
    if (pt->obs_.size() >= 30)
    {
      Feature *ref_ftr;
      pt->findMinScoreFeature(new_frame_->pos(), ref_ftr);
      pt->deleteFeatureRef(ref_ftr);
      // cout<<"pt->obs_.size() exceed 20 !!!!!!"<<endl;
    }
    // --- 执行添加操作 ---
    if (add_flag)
    {
      update_num += 1;
      update_flag[i] = 1;
      Vector3d f = cam->cam2world(pc);
      // 创建新的 Feature 对象，保存当前的所有观测信息
      // 参数包含：3D点指针、图像块数据、像素坐标、Bearing向量、当前帧位姿、金字塔层级
      Feature *ftr_new = new Feature(pt, patch_temp, pc, f, new_frame_->T_f_w_, visual_submap->search_levels[i]);
      ftr_new->img_ = img;
      ftr_new->id_ = new_frame_->id_;
      ftr_new->inv_expo_time_ = state->inv_expo_time;
      // 将新特征添加到 3D 点的观测列表中
      pt->addFrameRef(ftr_new);
    }
  }
  printf("[ VIO ] Update %d points in visual submap\n", update_num);
}

void VIOManager::updateReferencePatch(const VoxelMapType &plane_map, const VoxelMapLookUpType &plane_map_lookup)
{
  if (total_points == 0)
    return;
  // 遍历所有视觉地图点
  for (int i = 0; i < visual_submap->voxel_points.size(); i++)
  {
    std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i];
    // --- 筛选条件 ---
    // 1. 如果该点的法向量还没初始化，跳过
    if (!pt->is_normal_initialized_)
      continue;
    // 2. 如果该点已经收敛（位置和法向非常稳定），就不需要再更新了，跳过
    if (pt->is_converged_)
      continue;
    // 3. 如果观测帧太少（<=5），信息量不足，跳过
    if (pt->obs_.size() <= 5)
      continue;
    // 4. 如果该点在本次处理中没有被更新过（没有新观测），跳过
    if (update_flag[i] == 0)
      continue;
    // =========================================================
    // 第一部分：利用 LiDAR 平面地图优化视觉点法向量
    // =========================================================
    const V3D &p_w = pt->pos_;
    float loc_xyz[3];
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = p_w[j] / 0.5;
      if (loc_xyz[j] < 0)
      {
        loc_xyz[j] -= 1.0;
      }
    }
    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    // 在 LiDAR 平面地图中查找对应的体素
    auto iter = plane_map_lookup.find(position);
    if (iter != plane_map_lookup.end())
    {
      // 如果找到了对应的体素，进一步在八叉树中查找具体的叶子节点
      VoxelOctoTree *current_octo;
      current_octo = iter->second->second->find_correspond(p_w);
      // 如果该叶子节点确实拟合出了一个平面 (is_plane_ 为 true)
      if (current_octo->plane_ptr_->is_plane_)
      {
        VoxelPlane &plane = *current_octo->plane_ptr_;
        // 计算点到平面的距离 (点面距公式: d = n*p + d_)
        float dis_to_plane = plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_;
        float dis_to_plane_abs = fabs(dis_to_plane);
        // 计算点到平面中心点的距离平方
        float dis_to_center = (plane.center_(0) - p_w(0)) * (plane.center_(0) - p_w(0)) +
                              (plane.center_(1) - p_w(1)) * (plane.center_(1) - p_w(1)) + (plane.center_(2) - p_w(2)) * (plane.center_(2) - p_w(2));
        // 计算点在平面上的投影距离中心的距离
        float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);
        // 如果点在平面半径的3倍范围内 (认为匹配成功)
        if (range_dis <= 3 * plane.radius_)
        {
          // --- 不确定性分析 (Uncertainty Propagation) ---
          Eigen::Matrix<double, 1, 6> J_nq;
          J_nq.block<1, 3>(0, 0) = p_w - plane.center_; // 对法向量的导数项
          J_nq.block<1, 3>(0, 3) = -plane.normal_;      // 对中心的导数项
          // 计算点面距离的理论方差 sigma_l
          double sigma_l = J_nq * plane.plane_var_ * J_nq.transpose();
          // 加上视觉点本身协方差在法向上的投影
          sigma_l += plane.normal_.transpose() * pt->covariance_ * plane.normal_;
          // 3-Sigma 检验：如果实际点面距离小于 3倍标准差，认为该视觉点确实属于这个 LiDAR 平面
          if (dis_to_plane_abs < 3 * sqrt(sigma_l))
          {
            // V3D norm_vec(new_frame_->T_f_w_.rotation_matrix() * plane.normal_);
            // V3D pf(new_frame_->T_f_w_ * pt->pos_);
            // V3D pf_ref(pt->ref_patch->T_f_w_ * pt->pos_);
            // V3D norm_vec_ref(pt->ref_patch->T_f_w_.rotation_matrix() *
            // plane.normal); double cos_ref = pf_ref.dot(norm_vec_ref);

            // 判断方向：如果之前的法向和LiDAR平面法向点积<0，说明反向了，取反
            if (pt->previous_normal_.dot(plane.normal_) < 0)
            {
              pt->normal_ = -plane.normal_;
            }
            else
            {
              pt->normal_ = plane.normal_;
            }
            // 计算法向量的变化量
            double normal_update = (pt->normal_ - pt->previous_normal_).norm();
            // 更新 previous_normal
            pt->previous_normal_ = pt->normal_;
            // --- 收敛判断 ---
            // 如果法向量变化极小 (<0.0001) 且观测次数足够 (>10)
            // 认为该点已经稳定收敛到真实的物理平面上
            if (normal_update < 0.0001 && pt->obs_.size() > 10)
            {
              pt->is_converged_ = true; // 标记收敛，后续不再更新
              // visual_converged_point.push_back(pt);
            }
          }
        }
      }
    }
    // =========================================================
    // 第二部分：选择最佳参考补丁 (Reference Patch Selection)
    // 目的：在历史观测中找到最具代表性的一帧图像块
    // =========================================================
    float score_max = -1000.;
    // 外层循环：遍历该点的每一个历史观测帧 (作为候选参考帧 ref)
    for (auto it = pt->obs_.begin(), ite = pt->obs_.end(); it != ite; ++it)
    {
      Feature *ref_patch_temp = *it;              // 当前候选参考帧
      float *patch_temp = ref_patch_temp->patch_; // 候选补丁像素数据
      //// 初始化 NCC 计算所需的累加变量
      float NCC_up = 0.0;
      float NCC_down1 = 0.0;
      float NCC_down2 = 0.0;
      float NCC = 0.0;
      float score = 0.0;
      int count = 0;

      // --- 1. 计算观测视角得分 (Geometry) ---
      // 计算相机光心到点的向量 (在参考帧坐标系下)
      V3D pf = ref_patch_temp->T_f_w_ * pt->pos_;
      // 计算法向量 (在参考帧坐标系下)
      V3D norm_vec = ref_patch_temp->T_f_w_.rotation_matrix() * pt->normal_;
      pf.normalize();
      // 计算视线方向与法向量的夹角余弦值
      // cos_angle 越大 (越接近1)，说明正对着看，成像质量越好，畸变越小
      double cos_angle = pf.dot(norm_vec);
      // if(fabs(cos_angle) < 0.86) continue; // 20 degree

      // --- 计算候选补丁的均值 (用于 NCC) ---
      float ref_mean;
      // 如果没算过，就算一下
      if (abs(ref_patch_temp->mean_) < 1e-6)
      {
        float ref_sum = std::accumulate(patch_temp, patch_temp + patch_size_total, 0.0);
        ref_mean = ref_sum / patch_size_total;
        ref_patch_temp->mean_ = ref_mean;
      }

      // 内层循环：将当前候选帧与其他所有观测帧进行对比 (Calculate Consistency)
      for (auto itm = pt->obs_.begin(), itme = pt->obs_.end(); itm != itme; ++itm)
      {
        if ((*itm)->id_ == ref_patch_temp->id_)
          continue;
        float *patch_cache = (*itm)->patch_;
        // 计算其他补丁的均值
        float other_mean;
        // 如果没算过，就算一下
        if (abs((*itm)->mean_) < 1e-6)
        {
          float other_sum = std::accumulate(patch_cache, patch_cache + patch_size_total, 0.0);
          other_mean = other_sum / patch_size_total;
          (*itm)->mean_ = other_mean;
        }
        // --- 计算 NCC (归一化互相关) ---
        // 公式：Sum((A-meanA)*(B-meanB)) / sqrt(Sum((A-meanA)^2) * Sum((B-meanB)^2))
        for (int ind = 0; ind < patch_size_total; ind++)
        {
          NCC_up += (patch_temp[ind] - ref_mean) * (patch_cache[ind] - other_mean);
          NCC_down1 += (patch_temp[ind] - ref_mean) * (patch_temp[ind] - ref_mean);
          NCC_down2 += (patch_cache[ind] - other_mean) * (patch_cache[ind] - other_mean);
        }
        // 累加所有对比帧的 NCC 值
        NCC += fabs(NCC_up / sqrt(NCC_down1 * NCC_down2));
        count++;
      }

      // 计算平均 NCC：衡量当前候选补丁与其他补丁的“相似度”
      // 相似度越高，说明这个补丁越稳定，越适合做模板
      NCC = NCC / count;
      // --- 综合评分 ---
      // Score = 外观一致性(NCC) + 几何视角质量(cos_angle)
      score = NCC + cos_angle;

      ref_patch_temp->score_ = score;
      // --- 擂台法选最大值 ---
      if (score > score_max)
      {
        score_max = score;
        pt->ref_patch = ref_patch_temp;
        pt->has_ref_patch_ = true;
      }
    }
  }
}

void VIOManager::projectPatchFromRefToCur(const VoxelMapType &plane_map)
{
  if (total_points == 0)
    return;
  // if(new_frame_->id_ != 2) return; //124

  int patch_size = 25;
  string dir = string(ROOT_DIR) + "Log/ref_cur_combine/";

  cv::Mat result = cv::Mat::zeros(height, width, CV_8UC1);
  cv::Mat result_normal = cv::Mat::zeros(height, width, CV_8UC1);
  cv::Mat result_dense = cv::Mat::zeros(height, width, CV_8UC1);

  cv::Mat img_photometric_error = new_frame_->img_.clone();

  uchar *it = (uchar *)result.data;
  uchar *it_normal = (uchar *)result_normal.data;
  uchar *it_dense = (uchar *)result_dense.data;

  struct pixel_member
  {
    Vector2f pixel_pos;
    uint8_t pixel_value;
  };

  int num = 0;
  for (int i = 0; i < visual_submap->voxel_points.size(); i++)
  {
    std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i];

    if (pt->is_normal_initialized_)
    {
      Feature *ref_ftr;
      ref_ftr = pt->ref_patch;
      // Feature* ref_ftr;
      V2D pc(new_frame_->w2c(pt->pos_));
      V2D pc_prior(new_frame_->w2c_prior(pt->pos_));

      V3D norm_vec(ref_ftr->T_f_w_.rotation_matrix() * pt->normal_);
      V3D pf(ref_ftr->T_f_w_ * pt->pos_);

      if (pf.dot(norm_vec) < 0)
        norm_vec = -norm_vec;

      // norm_vec << norm_vec(1), norm_vec(0), norm_vec(2);
      cv::Mat img_cur = new_frame_->img_;
      cv::Mat img_ref = ref_ftr->img_;

      SE3 T_cur_ref = new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse();
      Matrix2d A_cur_ref;
      getWarpMatrixAffineHomography(*cam, ref_ftr->px_, pf, norm_vec, T_cur_ref, 0, A_cur_ref);

      // const Matrix2f A_ref_cur = A_cur_ref.inverse().cast<float>();
      int search_level = getBestSearchLevel(A_cur_ref.inverse(), 2);

      double D = A_cur_ref.determinant();
      if (D > 3)
        continue;

      num++;

      cv::Mat ref_cur_combine_temp;
      int radius = 20;
      cv::hconcat(img_cur, img_ref, ref_cur_combine_temp);
      cv::cvtColor(ref_cur_combine_temp, ref_cur_combine_temp, CV_GRAY2BGR);

      getImagePatch(img_cur, pc, patch_buffer.data(), 0);

      float error_est = 0.0;
      float error_gt = 0.0;

      for (int ind = 0; ind < patch_size_total; ind++)
      {
        error_est += (ref_ftr->inv_expo_time_ * visual_submap->warp_patch[i][ind] - state->inv_expo_time * patch_buffer[ind]) *
                     (ref_ftr->inv_expo_time_ * visual_submap->warp_patch[i][ind] - state->inv_expo_time * patch_buffer[ind]);
      }
      std::string ref_est = "ref_est " + std::to_string(1.0 / ref_ftr->inv_expo_time_);
      std::string cur_est = "cur_est " + std::to_string(1.0 / state->inv_expo_time);
      std::string cur_propa = "cur_gt " + std::to_string(error_gt);
      std::string cur_optimize = "cur_est " + std::to_string(error_est);

      cv::putText(ref_cur_combine_temp, ref_est, cv::Point2f(ref_ftr->px_[0] + img_cur.cols - 40, ref_ftr->px_[1] + 40), cv::FONT_HERSHEY_COMPLEX, 0.4,
                  cv::Scalar(0, 255, 0), 1, 8, 0);

      cv::putText(ref_cur_combine_temp, cur_est, cv::Point2f(pc[0] - 40, pc[1] + 40), cv::FONT_HERSHEY_COMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, 8, 0);
      cv::putText(ref_cur_combine_temp, cur_propa, cv::Point2f(pc[0] - 40, pc[1] + 60), cv::FONT_HERSHEY_COMPLEX, 0.4, cv::Scalar(0, 0, 255), 1, 8,
                  0);
      cv::putText(ref_cur_combine_temp, cur_optimize, cv::Point2f(pc[0] - 40, pc[1] + 80), cv::FONT_HERSHEY_COMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, 8,
                  0);

      cv::rectangle(ref_cur_combine_temp, cv::Point2f(ref_ftr->px_[0] + img_cur.cols - radius, ref_ftr->px_[1] - radius),
                    cv::Point2f(ref_ftr->px_[0] + img_cur.cols + radius, ref_ftr->px_[1] + radius), cv::Scalar(0, 0, 255), 1);
      cv::rectangle(ref_cur_combine_temp, cv::Point2f(pc[0] - radius, pc[1] - radius), cv::Point2f(pc[0] + radius, pc[1] + radius),
                    cv::Scalar(0, 255, 0), 1);
      cv::rectangle(ref_cur_combine_temp, cv::Point2f(pc_prior[0] - radius, pc_prior[1] - radius),
                    cv::Point2f(pc_prior[0] + radius, pc_prior[1] + radius), cv::Scalar(255, 255, 255), 1);
      cv::circle(ref_cur_combine_temp, cv::Point2f(ref_ftr->px_[0] + img_cur.cols, ref_ftr->px_[1]), 1, cv::Scalar(0, 0, 255), -1, 8);
      cv::circle(ref_cur_combine_temp, cv::Point2f(pc[0], pc[1]), 1, cv::Scalar(0, 255, 0), -1, 8);
      cv::circle(ref_cur_combine_temp, cv::Point2f(pc_prior[0], pc_prior[1]), 1, cv::Scalar(255, 255, 255), -1, 8);
      cv::imwrite(dir + std::to_string(new_frame_->id_) + "_" + std::to_string(ref_ftr->id_) + "_" + std::to_string(num) + ".png",
                  ref_cur_combine_temp);

      std::vector<std::vector<pixel_member>> pixel_warp_matrix;

      for (int y = 0; y < patch_size; ++y)
      {
        vector<pixel_member> pixel_warp_vec;
        for (int x = 0; x < patch_size; ++x) //, ++patch_ptr)
        {
          Vector2f px_patch(x - patch_size / 2, y - patch_size / 2);
          px_patch *= (1 << search_level);
          const Vector2f px_ref(px_patch + ref_ftr->px_.cast<float>());
          uint8_t pixel_value = (uint8_t)vk::interpolateMat_8u(img_ref, px_ref[0], px_ref[1]);

          const Vector2f px(A_cur_ref.cast<float>() * px_patch + pc.cast<float>());
          if (px[0] < 0 || px[1] < 0 || px[0] >= img_cur.cols - 1 || px[1] >= img_cur.rows - 1)
            continue;
          else
          {
            pixel_member pixel_warp;
            pixel_warp.pixel_pos << px[0], px[1];
            pixel_warp.pixel_value = pixel_value;
            pixel_warp_vec.push_back(pixel_warp);
          }
        }
        pixel_warp_matrix.push_back(pixel_warp_vec);
      }

      float x_min = 1000;
      float y_min = 1000;
      float x_max = 0;
      float y_max = 0;

      for (int i = 0; i < pixel_warp_matrix.size(); i++)
      {
        vector<pixel_member> pixel_warp_row = pixel_warp_matrix[i];
        for (int j = 0; j < pixel_warp_row.size(); j++)
        {
          float x_temp = pixel_warp_row[j].pixel_pos[0];
          float y_temp = pixel_warp_row[j].pixel_pos[1];
          if (x_temp < x_min)
            x_min = x_temp;
          if (y_temp < y_min)
            y_min = y_temp;
          if (x_temp > x_max)
            x_max = x_temp;
          if (y_temp > y_max)
            y_max = y_temp;
        }
      }
      int x_min_i = floor(x_min);
      int y_min_i = floor(y_min);
      int x_max_i = ceil(x_max);
      int y_max_i = ceil(y_max);
      Matrix2f A_cur_ref_Inv = A_cur_ref.inverse().cast<float>();
      for (int i = x_min_i; i < x_max_i; i++)
      {
        for (int j = y_min_i; j < y_max_i; j++)
        {
          Eigen::Vector2f pc_temp(i, j);
          Vector2f px_patch = A_cur_ref_Inv * (pc_temp - pc.cast<float>());
          if (px_patch[0] > (-patch_size / 2 * (1 << search_level)) && px_patch[0] < (patch_size / 2 * (1 << search_level)) &&
              px_patch[1] > (-patch_size / 2 * (1 << search_level)) && px_patch[1] < (patch_size / 2 * (1 << search_level)))
          {
            const Vector2f px_ref(px_patch + ref_ftr->px_.cast<float>());
            uint8_t pixel_value = (uint8_t)vk::interpolateMat_8u(img_ref, px_ref[0], px_ref[1]);
            it_normal[width * j + i] = pixel_value;
          }
        }
      }
    }
  }
  for (int i = 0; i < visual_submap->voxel_points.size(); i++)
  {
    std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i];

    if (!pt->is_normal_initialized_)
      continue;

    Feature *ref_ftr;
    V2D pc(new_frame_->w2c(pt->pos_));
    ref_ftr = pt->ref_patch;

    Matrix2d A_cur_ref;
    getWarpMatrixAffine(*cam, ref_ftr->px_, ref_ftr->f_, (ref_ftr->pos() - pt->pos_).norm(), new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse(), 0, 0,
                        patch_size_half, A_cur_ref);
    int search_level = getBestSearchLevel(A_cur_ref.inverse(), 2);
    double D = A_cur_ref.determinant();
    if (D > 3)
      continue;

    cv::Mat img_cur = new_frame_->img_;
    cv::Mat img_ref = ref_ftr->img_;
    for (int y = 0; y < patch_size; ++y)
    {
      for (int x = 0; x < patch_size; ++x) //, ++patch_ptr)
      {
        Vector2f px_patch(x - patch_size / 2, y - patch_size / 2);
        px_patch *= (1 << search_level);
        const Vector2f px_ref(px_patch + ref_ftr->px_.cast<float>());
        uint8_t pixel_value = (uint8_t)vk::interpolateMat_8u(img_ref, px_ref[0], px_ref[1]);

        const Vector2f px(A_cur_ref.cast<float>() * px_patch + pc.cast<float>());
        if (px[0] < 0 || px[1] < 0 || px[0] >= img_cur.cols - 1 || px[1] >= img_cur.rows - 1)
          continue;
        else
        {
          int col = int(px[0]);
          int row = int(px[1]);
          it[width * row + col] = pixel_value;
        }
      }
    }
  }
  cv::Mat ref_cur_combine;
  cv::Mat ref_cur_combine_normal;
  cv::Mat ref_cur_combine_error;

  cv::hconcat(result, new_frame_->img_, ref_cur_combine);
  cv::hconcat(result_normal, new_frame_->img_, ref_cur_combine_normal);

  cv::cvtColor(ref_cur_combine, ref_cur_combine, CV_GRAY2BGR);
  cv::cvtColor(ref_cur_combine_normal, ref_cur_combine_normal, CV_GRAY2BGR);
  cv::absdiff(img_photometric_error, result_normal, img_photometric_error);
  cv::hconcat(img_photometric_error, new_frame_->img_, ref_cur_combine_error);

  cv::imwrite(dir + std::to_string(new_frame_->id_) + "_0_" + ".png", ref_cur_combine);
  cv::imwrite(dir + std::to_string(new_frame_->id_) + +"_0_" +
                  "photometric"
                  ".png",
              ref_cur_combine_error);
  cv::imwrite(dir + std::to_string(new_frame_->id_) + "_0_" + "normal" + ".png", ref_cur_combine_normal);
}

void VIOManager::precomputeReferencePatches(int level)
{
  double t1 = omp_get_wtime();
  if (total_points == 0)
    return;
  MD(1, 2)
  Jimg;
  MD(2, 3)
  Jdpi;
  MD(1, 3)
  Jdphi, Jdp, JdR, Jdt;

  const int H_DIM = total_points * patch_size_total;

  H_sub_inv.resize(H_DIM, 6);
  H_sub_inv.setZero();
  M3D p_w_hat;

  for (int i = 0; i < total_points; i++)
  {
    const int scale = (1 << level);

    std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i];
    cv::Mat img = pt->ref_patch->img_;

    if (pt == nullptr)
      continue;

    double depth((pt->pos_ - pt->ref_patch->pos()).norm());
    V3D pf = pt->ref_patch->f_ * depth;
    V2D pc = pt->ref_patch->px_;
    M3D R_ref_w = pt->ref_patch->T_f_w_.rotation_matrix();

    computeProjectionJacobian(pf, Jdpi);
    p_w_hat << SKEW_SYM_MATRX(pt->pos_);

    const float u_ref = pc[0];
    const float v_ref = pc[1];
    const int u_ref_i = floorf(pc[0] / scale) * scale;
    const int v_ref_i = floorf(pc[1] / scale) * scale;
    const float subpix_u_ref = (u_ref - u_ref_i) / scale;
    const float subpix_v_ref = (v_ref - v_ref_i) / scale;
    const float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
    const float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
    const float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
    const float w_ref_br = subpix_u_ref * subpix_v_ref;

    for (int x = 0; x < patch_size; x++)
    {
      uint8_t *img_ptr = (uint8_t *)img.data + (v_ref_i + x * scale - patch_size_half * scale) * width + u_ref_i - patch_size_half * scale;
      for (int y = 0; y < patch_size; ++y, img_ptr += scale)
      {
        float du =
            0.5f *
            ((w_ref_tl * img_ptr[scale] + w_ref_tr * img_ptr[scale * 2] + w_ref_bl * img_ptr[scale * width + scale] +
              w_ref_br * img_ptr[scale * width + scale * 2]) -
             (w_ref_tl * img_ptr[-scale] + w_ref_tr * img_ptr[0] + w_ref_bl * img_ptr[scale * width - scale] + w_ref_br * img_ptr[scale * width]));
        float dv =
            0.5f *
            ((w_ref_tl * img_ptr[scale * width] + w_ref_tr * img_ptr[scale + scale * width] + w_ref_bl * img_ptr[width * scale * 2] +
              w_ref_br * img_ptr[width * scale * 2 + scale]) -
             (w_ref_tl * img_ptr[-scale * width] + w_ref_tr * img_ptr[-scale * width + scale] + w_ref_bl * img_ptr[0] + w_ref_br * img_ptr[scale]));

        Jimg << du, dv;
        Jimg = Jimg * (1.0 / scale);

        JdR = Jimg * Jdpi * R_ref_w * p_w_hat;
        Jdt = -Jimg * Jdpi * R_ref_w;

        H_sub_inv.block<1, 6>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt;
      }
    }
  }
  has_ref_patch_cache = true;
}

void VIOManager::updateStateInverse(cv::Mat img, int level)
{
  if (total_points == 0)
    return;
  StatesGroup old_state = (*state);
  V2D pc;
  MD(1, 2)
  Jimg;
  MD(2, 3)
  Jdpi;
  MD(1, 3)
  Jdphi, Jdp, JdR, Jdt;
  VectorXd z;
  MatrixXd H_sub;
  bool EKF_end = false;
  float last_error = std::numeric_limits<float>::max();
  compute_jacobian_time = update_ekf_time = 0.0;
  M3D P_wi_hat;
  bool z_init = true;
  const int H_DIM = total_points * patch_size_total;

  z.resize(H_DIM);
  z.setZero();

  H_sub.resize(H_DIM, 6);
  H_sub.setZero();

  for (int iteration = 0; iteration < max_iterations; iteration++)
  {
    double t1 = omp_get_wtime();
    double count_outlier = 0;
    if (has_ref_patch_cache == false)
      precomputeReferencePatches(level);
    int n_meas = 0;
    float error = 0.0;
    M3D Rwi(state->rot_end);
    V3D Pwi(state->pos_end);
    P_wi_hat << SKEW_SYM_MATRX(Pwi);
    Rcw = Rci * Rwi.transpose();
    Pcw = -Rci * Rwi.transpose() * Pwi + Pci;

    M3D p_hat;

    for (int i = 0; i < total_points; i++)
    {
      float patch_error = 0.0;

      const int scale = (1 << level);

      std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i];

      if (pt == nullptr)
        continue;

      V3D pf = Rcw * pt->pos_ + Pcw;
      pc = cam->world2cam(pf);

      const float u_ref = pc[0];
      const float v_ref = pc[1];
      const int u_ref_i = floorf(pc[0] / scale) * scale;
      const int v_ref_i = floorf(pc[1] / scale) * scale;
      const float subpix_u_ref = (u_ref - u_ref_i) / scale;
      const float subpix_v_ref = (v_ref - v_ref_i) / scale;
      const float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
      const float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
      const float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
      const float w_ref_br = subpix_u_ref * subpix_v_ref;

      vector<float> P = visual_submap->warp_patch[i];
      for (int x = 0; x < patch_size; x++)
      {
        uint8_t *img_ptr = (uint8_t *)img.data + (v_ref_i + x * scale - patch_size_half * scale) * width + u_ref_i - patch_size_half * scale;
        for (int y = 0; y < patch_size; ++y, img_ptr += scale)
        {
          double res = w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[scale] + w_ref_bl * img_ptr[scale * width] +
                       w_ref_br * img_ptr[scale * width + scale] - P[patch_size_total * level + x * patch_size + y];
          z(i * patch_size_total + x * patch_size + y) = res;
          patch_error += res * res;
          MD(1, 3)
          J_dR = H_sub_inv.block<1, 3>(i * patch_size_total + x * patch_size + y, 0);
          MD(1, 3)
          J_dt = H_sub_inv.block<1, 3>(i * patch_size_total + x * patch_size + y, 3);
          JdR = J_dR * Rwi + J_dt * P_wi_hat * Rwi;
          Jdt = J_dt * Rwi;
          H_sub.block<1, 6>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt;
          n_meas++;
        }
      }
      visual_submap->errors[i] = patch_error;
      error += patch_error;
    }

    error = error / n_meas;

    compute_jacobian_time += omp_get_wtime() - t1;

    double t3 = omp_get_wtime();

    if (error <= last_error)
    {
      old_state = (*state);
      last_error = error;

      auto &&H_sub_T = H_sub.transpose();
      H_T_H.setZero();
      G.setZero();
      H_T_H.block<6, 6>(0, 0) = H_sub_T * H_sub;
      MD(DIM_STATE, DIM_STATE) &&K_1 = (H_T_H + (state->cov / img_point_cov).inverse()).inverse();
      auto &&HTz = H_sub_T * z;
      auto vec = (*state_propagat) - (*state);
      G.block<DIM_STATE, 6>(0, 0) = K_1.block<DIM_STATE, 6>(0, 0) * H_T_H.block<6, 6>(0, 0);
      auto solution = -K_1.block<DIM_STATE, 6>(0, 0) * HTz + vec - G.block<DIM_STATE, 6>(0, 0) * vec.block<6, 1>(0, 0);
      (*state) += solution;
      auto &&rot_add = solution.block<3, 1>(0, 0);
      auto &&t_add = solution.block<3, 1>(3, 0);

      if ((rot_add.norm() * 57.3f < 0.001f) && (t_add.norm() * 100.0f < 0.001f))
      {
        EKF_end = true;
      }
    }
    else
    {
      (*state) = old_state;
      EKF_end = true;
    }

    update_ekf_time += omp_get_wtime() - t3;

    if (iteration == max_iterations || EKF_end)
      break;
  }
}

void VIOManager::updateState(cv::Mat img, int level)
{
  // 若没有特征点（无视觉观测），直接返回，不更新状态
  if (total_points == 0)
    return;
  // 保存当前状态的副本，用于后续误差增大时的回滚
  StatesGroup old_state = (*state);

  VectorXd z;                                           // 视觉残差向量：所有像素残差的集合
  MatrixXd H_sub;                                       // 雅可比矩阵：残差对状态的偏导数（视觉观测雅可比）
  bool EKF_end = false;                                 // IEKF迭代终止标志
  float last_error = std::numeric_limits<float>::max(); // 上一次迭代的平均残差（初始化为最大值）

  const int H_DIM = total_points * patch_size_total; // 残差总维度 = 特征点数 × 单个补丁像素数（patch_size×patch_size）
  z.resize(H_DIM);                                   // 初始化残差向量维度
  z.setZero();                                       // 残差向量初始化为0
  H_sub.resize(H_DIM, 7);                            // 初始化雅可比维度：残差维度 × 状态维度（6位姿+1曝光）
  H_sub.setZero();                                   // 雅可比矩阵初始化为0

  // IEKF迭代优化循环（最多迭代max_iterations次）
  for (int iteration = 0; iteration < max_iterations; iteration++)
  {
    double t1 = omp_get_wtime(); // 记录雅可比计算开始时间（用于性能统计）

    M3D Rwi(state->rot_end);
    V3D Pwi(state->pos_end);
    Rcw = Rci * Rwi.transpose();
    Pcw = -Rci * Rwi.transpose() * Pwi + Pci;
    Jdp_dt = Rci * Rwi.transpose(); // 位置对时间的导数相关矩阵

    float error = 0.0; // 当前迭代的总残差平方和
    int n_meas = 0;    // 有效测量数（参与计算的像素数）
// int max_threads = omp_get_max_threads();
// int desired_threads = std::min(max_threads, total_points);
// omp_set_num_threads(desired_threads);
// 开启OpenMP并行加速（宏定义MP_EN控制），并行处理所有特征点，累积误差和测量数
#ifdef MP_EN
    omp_set_num_threads(MP_PROC_NUM);
#pragma omp parallel for reduction(+ : error, n_meas)
#endif
    // 遍历所有特征点，计算每个特征点对应补丁的残差和雅可比
    for (int i = 0; i < total_points; i++)
    {
      // printf("thread is %d, i=%d, i address is %p\n", omp_get_thread_num(), i, &i);
      MD(1, 2)
      Jimg; // 残差对像素坐标的导数（图像梯度）
      MD(2, 3)
      Jdpi; // 像素坐标对相机系3D点的投影雅可比
      MD(1, 3)
      Jdphi, Jdp, JdR, Jdt; // 残差对旋转/位置/状态旋转/状态位置的导数

      float patch_error = 0.0;                            // 当前特征点补丁的残差平方和
      int search_level = visual_submap->search_levels[i]; // 该特征点的搜索层级（多尺度匹配用）
      int pyramid_level = level + search_level;           // 实际使用的金字塔层级
      int scale = (1 << pyramid_level);                   // 金字塔缩放因子（2^pyramid_level，低层级=高分辨率）
      float inv_scale = 1.0f / scale;                     // 缩放因子的倒数

      std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i]; // 从视觉子图中获取当前特征点（3D点）

      if (pt == nullptr)
        continue; // 特征点为空，跳过该点

      // 1. 3D点坐标变换：世界系→相机系
      V3D pf = Rcw * pt->pos_ + Pcw;
      // 2. 相机系3D点→像素系投影（应用相机内参）
      V2D pc = cam->world2cam(pf);
      // 第二部：计算投影雅可比Jdpi：d(像素坐标)/d(相机系3D点)
      computeProjectionJacobian(pf, Jdpi);
      M3D p_hat;
      p_hat << SKEW_SYM_MATRX(pf); // 构建pf的反对称矩阵（用于旋转扰动的叉乘计算）

      // 亚像素插值相关计算（解决投影坐标非整数问题，提升精度）
      float u_ref = pc[0]; // 投影后的uv坐标
      float v_ref = pc[1]; // 投影后的v坐标
      // floorf(...) * scale 的作用是找到当前金字塔层级下的“左上角”整数格点
      // 例如：u=103.5, scale=2 (level 1)
      // 103.5 / 2 = 51.75 -> floor -> 51 -> 51 * 2 = 102
      // 也就是在 scale=2 的网格里，103.5 落在 102 和 104 之间，左边基准是 102
      int u_ref_i = floorf(pc[0] / scale) * scale;
      int v_ref_i = floorf(pc[1] / scale) * scale;
      // 计算浮点坐标距离整数锚点的相对偏移，归一化到 [0, 1] 之间
      float subpix_u_ref = (u_ref - u_ref_i) / scale;
      float subpix_v_ref = (v_ref - v_ref_i) / scale;
      // 双线性插值权重（四个相邻整数像素的权重）
      float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref); // 左上像素权重
      float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);         // 右上像素权重
      float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;         // 左下像素权重
      float w_ref_br = subpix_u_ref * subpix_v_ref;                 // 右下像素权重

      // 从视觉子图中获取参考帧的补丁像素值和参考帧曝光时间倒数
      vector<float> P = visual_submap->warp_patch[i];        // P: 参考帧中该特征点的模板补丁
      double inv_ref_expo = visual_submap->inv_expo_list[i]; // 参考帧曝光时间的倒数（固定值）
      // ROS_ERROR("inv_ref_expo: %.3lf, state->inv_expo_time: %.3lf\n", inv_ref_expo, state->inv_expo_time);

      // 遍历补丁的每个像素
      for (int x = 0; x < patch_size; x++)
      {
        // 计算当前像素在图像中的数据指针（按金字塔缩放定位）
        // 模拟了在低分辨率图像上取样，但实际上是在原图上操作
        uint8_t *img_ptr = (uint8_t *)img.data + (v_ref_i + x * scale - patch_size_half * scale) * width + u_ref_i - patch_size_half * scale;
        for (int y = 0; y < patch_size; ++y, img_ptr += scale)
        {
          // 第一步：计算图像梯度
          float du =
              0.5f *
              ((w_ref_tl * img_ptr[scale] + w_ref_tr * img_ptr[scale * 2] + w_ref_bl * img_ptr[scale * width + scale] +
                w_ref_br * img_ptr[scale * width + scale * 2]) -
               (w_ref_tl * img_ptr[-scale] + w_ref_tr * img_ptr[0] + w_ref_bl * img_ptr[scale * width - scale] + w_ref_br * img_ptr[scale * width]));
          float dv =
              0.5f *
              ((w_ref_tl * img_ptr[scale * width] + w_ref_tr * img_ptr[scale + scale * width] + w_ref_bl * img_ptr[width * scale * 2] +
                w_ref_br * img_ptr[width * scale * 2 + scale]) -
               (w_ref_tl * img_ptr[-scale * width] + w_ref_tr * img_ptr[-scale * width + scale] + w_ref_bl * img_ptr[0] + w_ref_br * img_ptr[scale]));

          // 第二步：构建残差对像素坐标的导数Jimg（图像梯度）
          Jimg << du, dv;
          Jimg = Jimg * state->inv_expo_time; // 乘以当前曝光时间倒数（曝光对梯度的影响）
          Jimg = Jimg * inv_scale;            // 乘以金字塔缩放倒数（分辨率适配）
          // 第四步：计算相机系扰动导数:计算相机坐标系下的点随相机自身的旋转扰动和位移扰动的变化
          // Rp=(I+[d_phi]x)p=p-[p]x*d_phi; d_p/dphi=-[p]x;根据扰动定义的左右乘不同，符号可能为正
          Jdphi = Jimg * Jdpi * p_hat; // 对应： 图像梯度 * 投影雅可比 * 反对称矩阵
          // dp/dp = I或-I，取决于扰动是加在点上还是相机光心上
          Jdp = -Jimg * Jdpi; // 对应： 图像梯度 * 投影雅可比 * (-Identity)
          // 第五步：映射到全局状态:pc=Rcw*pw+tcw=Rci(Riw*pw+tiw)+tci=Rci*Riw*pw+Rci*tiw+tic
          // 残差对旋转的导数拆成了两部分：自转 + 公转（杆臂）
          // d_phi_c = Rci*d_phi_i; d_phi_c/d_phi_i=Rci;
          // p_wc = p_wi + Rwi*pic; d_wc=Rwi*[d_phi_i]x*pic; d_pc = Rcw*d_wc=Rci*[d_phi_i]x*pic=-Rci*[pic]x*d_phi_i;d_pc/d_phi_i=-Rci*[pic]x
          JdR = Jdphi * Jdphi_dR + Jdp * Jdp_dR; // 残差对状态旋转的导数：Jdphi_dR = Rci;tmp << SKEW_SYM_MATRX(Pic)；Jdp_dR = -Rci * tmp;
          // d_pc = Rcw*d_pw; d_pc/d_pw=Rcw; Jdp_dt=Rcw
          Jdt = Jdp * Jdp_dt;

          // 双线性插值计算当前图像补丁的像素值（亚像素精度）
          double cur_value =
              w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[scale] + w_ref_bl * img_ptr[scale * width] + w_ref_br * img_ptr[scale * width + scale];
          // 计算光度残差：消除曝光差异后，当前补丁与参考补丁的像素差值
          double res = state->inv_expo_time * cur_value - inv_ref_expo * P[patch_size_total * level + x * patch_size + y];
          // 将当前像素的残差存入残差向量z（按特征点+补丁像素索引定位）
          z(i * patch_size_total + x * patch_size + y) = res;
          // 累积当前补丁的残差平方和，统计有效测量数
          patch_error += res * res;
          n_meas += 1;
          // 填充雅可比矩阵H_sub：当前残差对状态的导数
          // 开启曝光估计（状态维度7：3旋转+3位置+1曝光）
          // 关闭曝光估计（状态维度6：3旋转+3位置）
          if (exposure_estimate_en)
          {
            H_sub.block<1, 7>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt, cur_value;
          }
          else
          {
            H_sub.block<1, 6>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt;
          }
        }
      }
      // 保存当前特征点的补丁残差（用于后续可能的异常值剔除）
      visual_submap->errors[i] = patch_error;
      // 累积所有特征点的残差平方和
      error += patch_error;
    }
    // 计算当前迭代的平均残差（残差平方和/有效测量数）
    error = error / n_meas;

    compute_jacobian_time += omp_get_wtime() - t1;

    // printf("\nPYRAMID LEVEL %i\n---------------\n", level);
    // std::cout << "It. " << iteration
    //           << "\t last_error = " << last_error
    //           << "\t new_error = " << error
    //           << std::endl;

    double t3 = omp_get_wtime();
    // 判断当前迭代是否有效（残差减小则更新状态，否则回滚）
    if (error <= last_error)
    {
      // 残差减小，更新旧状态为当前状态（用于下次迭代回滚）
      old_state = (*state);
      last_error = error;

      // K = (H.transpose() / img_point_cov * H + state->cov.inverse()).inverse() * H.transpose() / img_point_cov; auto
      // vec = (*state_propagat) - (*state); G = K*H;
      // (*state) += (-K*z + vec - G*vec);
      // IEKF核心：求解状态增量（融合视觉观测与惯性预测）
      auto &&H_sub_T = H_sub.transpose();        // 雅可比矩阵的转置
      H_T_H.setZero();                           // 初始化H^T*H矩阵（Gram矩阵）
      G.setZero();                               // 初始化增益相关矩阵G
      H_T_H.block<7, 7>(0, 0) = H_sub_T * H_sub; // 计算H^T*H（视觉观测的信息矩阵）
      // 计算滤波增益相关矩阵K_1：(H^T*H + (state_cov/meas_cov)⁻¹)⁻¹
      MD(DIM_STATE, DIM_STATE) &&K_1 = (H_T_H + (state->cov / img_point_cov).inverse()).inverse();
      auto &&HTz = H_sub_T * z; // 计算H^T*z（视觉观测的信息向量）
      // K = K_1.block<DIM_STATE,6>(0,0) * H_sub_T;
      auto vec = (*state_propagat) - (*state); // vec：惯性预测状态与当前估计状态的偏差（惯性预测的校正项）
      // 计算增益矩阵G：K_1 * H^T*H（平衡视觉观测与惯性预测的权重）
      G.block<DIM_STATE, 7>(0, 0) = K_1.block<DIM_STATE, 7>(0, 0) * H_T_H.block<7, 7>(0, 0);
      MD(DIM_STATE, 1)
      // 求解状态增量solution：视觉修正项 + 惯性预测融合项
      solution = -K_1.block<DIM_STATE, 7>(0, 0) * HTz + vec - G.block<DIM_STATE, 7>(0, 0) * vec.block<7, 1>(0, 0);
      // 更新当前状态（加上状态增量）
      (*state) += solution;
      // 提取状态增量中的旋转、位置、曝光增量（用于收敛判断）
      auto &&rot_add = solution.block<3, 1>(0, 0);  // 旋转增量（轴角形式）
      auto &&t_add = solution.block<3, 1>(3, 0);    // 位置增量
      auto &&expo_add = solution.block<1, 1>(6, 0); // 曝光增量
      // if ((rot_add.norm() * 57.3f < 0.001f) && (t_add.norm() * 100.0f < 0.001f) && (expo_add.norm() < 0.001f)) EKF_end = true;
      // 收敛判断：旋转增量<0.001°（弧度转角度×57.3）、位置增量<0.001cm（米转厘米×100）
      if ((rot_add.norm() * 57.3f < 0.001f) && (t_add.norm() * 100.0f < 0.001f))
        EKF_end = true;
    }
    else
    {
      // 残差增大，迭代无效，回滚到上一次的最优状态
      (*state) = old_state;
      EKF_end = true; // 终止迭代
    }

    update_ekf_time += omp_get_wtime() - t3;
    // 迭代终止条件：达到最大迭代次数 或 满足收敛条件
    if (iteration == max_iterations || EKF_end)
      break;
  }
  // if (state->inv_expo_time < 0.0)  {ROS_ERROR("reset expo time!!!!!!!!!!\n"); state->inv_expo_time = 0.0;}
}

void VIOManager::updateFrameState(StatesGroup state)
{
  M3D Rwi(state.rot_end);
  V3D Pwi(state.pos_end);
  Rcw = Rci * Rwi.transpose();
  Pcw = -Rci * Rwi.transpose() * Pwi + Pci;
  new_frame_->T_f_w_ = SE3(Rcw, Pcw);
}

void VIOManager::plotTrackedPoints()
{
  int total_points = visual_submap->voxel_points.size();
  if (total_points == 0)
    return;
  // int inlier_count = 0;
  // for (int i = 0; i < img_cp.rows / grid_size; i++)
  // {
  //   cv::line(img_cp, cv::Poaint2f(0, grid_size * i), cv::Point2f(img_cp.cols, grid_size * i), cv::Scalar(255, 255, 255), 1, CV_AA);
  // }
  // for (int i = 0; i < img_cp.cols / grid_size; i++)
  // {
  //   cv::line(img_cp, cv::Point2f(grid_size * i, 0), cv::Point2f(grid_size * i, img_cp.rows), cv::Scalar(255, 255, 255), 1, CV_AA);
  // }
  // for (int i = 0; i < img_cp.rows / grid_size; i++)
  // {
  //   cv::line(img_cp, cv::Point2f(0, grid_size * i), cv::Point2f(img_cp.cols, grid_size * i), cv::Scalar(255, 255, 255), 1, CV_AA);
  // }
  // for (int i = 0; i < img_cp.cols / grid_size; i++)
  // {
  //   cv::line(img_cp, cv::Point2f(grid_size * i, 0), cv::Point2f(grid_size * i, img_cp.rows), cv::Scalar(255, 255, 255), 1, CV_AA);
  // }
  for (int i = 0; i < total_points; i++)
  {
    std::shared_ptr<VisualPoint> pt = visual_submap->voxel_points[i];
    V2D pc(new_frame_->w2c(pt->pos_));

    if (visual_submap->errors[i] <= visual_submap->propa_errors[i])
    {
      // inlier_count++;
      cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 7, cv::Scalar(0, 255, 0), -1, 8); // Green Sparse Align tracked
    }
    else
    {
      cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 7, cv::Scalar(255, 0, 0), -1, 8); // Blue Sparse Align tracked
    }
  }
  // std::string text = std::to_string(inlier_count) + " " + std::to_string(total_points);
  // cv::Point2f origin;
  // origin.x = img_cp.cols - 110;
  // origin.y = 20;
  // cv::putText(img_cp, text, origin, cv::FONT_HERSHEY_COMPLEX, 0.7, cv::Scalar(0, 255, 0), 2, 8, 0);
}

V3F VIOManager::getInterpolatedPixel(cv::Mat img, V2D pc)
{
  const float u_ref = pc[0];
  const float v_ref = pc[1];
  const int u_ref_i = floorf(pc[0]);
  const int v_ref_i = floorf(pc[1]);
  const float subpix_u_ref = (u_ref - u_ref_i);
  const float subpix_v_ref = (v_ref - v_ref_i);
  const float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
  const float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
  const float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
  const float w_ref_br = subpix_u_ref * subpix_v_ref;
  uint8_t *img_ptr = (uint8_t *)img.data + ((v_ref_i)*width + (u_ref_i)) * 3;
  float B = w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[0 + 3] + w_ref_bl * img_ptr[width * 3] + w_ref_br * img_ptr[width * 3 + 0 + 3];
  float G = w_ref_tl * img_ptr[1] + w_ref_tr * img_ptr[1 + 3] + w_ref_bl * img_ptr[1 + width * 3] + w_ref_br * img_ptr[width * 3 + 1 + 3];
  float R = w_ref_tl * img_ptr[2] + w_ref_tr * img_ptr[2 + 3] + w_ref_bl * img_ptr[2 + width * 3] + w_ref_br * img_ptr[width * 3 + 2 + 3];
  V3F pixel(B, G, R);
  return pixel;
}

void VIOManager::dumpDataForColmap()
{
  static int cnt = 1;
  std::ostringstream ss;
  ss << std::setw(5) << std::setfill('0') << cnt;
  std::string cnt_str = ss.str();
  std::string image_path = std::string(ROOT_DIR) + "Log/Colmap/images/" + cnt_str + ".png";

  cv::Mat img_rgb_undistort;
  pinhole_cam->undistortImage(img_rgb, img_rgb_undistort);
  cv::imwrite(image_path, img_rgb_undistort);

  Eigen::Quaterniond q(new_frame_->T_f_w_.rotation_matrix());
  Eigen::Vector3d t = new_frame_->T_f_w_.translation();
  fout_colmap << cnt << " "
              << std::fixed << std::setprecision(6) // 保证浮点数精度为6位
              << q.w() << " " << q.x() << " " << q.y() << " " << q.z() << " "
              << t.x() << " " << t.y() << " " << t.z() << " "
              << 1 << " " // CAMERA_ID (假设相机ID为1)
              << cnt_str << ".png" << std::endl;
  fout_colmap << "0.0 0.0 -1" << std::endl;
  cnt++;
}

void VIOManager::processFrame(cv::Mat &img, vector<pointWithVar> &pg, const VoxelMapType &feat_map, const VoxelMapLookUpType &feat_map_lookup, double img_time)
{
  // 1 图像预处理
  if (width != img.cols || height != img.rows)
  {
    if (img.empty())
      printf("[ VIO ] Empty Image!\n");
    cv::resize(img, img, cv::Size(img.cols * image_resize_factor, img.rows * image_resize_factor), 0, 0, CV_INTER_LINEAR);
  }
  img_rgb = img.clone();
  img_cp = img.clone();
  // img_test = img.clone();

  if (img.channels() == 3)
    cv::cvtColor(img, img, CV_BGR2GRAY);

  new_frame_.reset(new Frame(cam, img));
  // 状态同步：Rcw和Pcw
  std::cout << "into updateFrameState\n";
  updateFrameState(*state);
  // 初始化网格
  std::cout << "into resetGrid\n";
  resetGrid();

  double t1 = omp_get_wtime();
  // 2 地图投影与数据关联
  std::cout << "into retrieveFromVisualSparseMap\n";
  retrieveFromVisualSparseMap(img, pg, feat_map, feat_map_lookup);

  double t2 = omp_get_wtime();

  // 3 计算雅可比和状态更新
  std::cout << "into computeJacobianAndUpdateEKF\n";
  computeJacobianAndUpdateEKF(img);

  double t3 = omp_get_wtime();

  // 4 生成视觉地图点
  std::cout << "into generateVisualMapPoints\n";
  generateVisualMapPoints(img, pg);

  double t4 = omp_get_wtime();
  std::cout << "into plotTrackedPoints\n";
  plotTrackedPoints();

  if (plot_flag)
    projectPatchFromRefToCur(feat_map);

  double t5 = omp_get_wtime();

  // 5 维护和更新全局地图点
  std::cout << "into updateVisualMapPoints\n";
  updateVisualMapPoints(img);

  double t6 = omp_get_wtime();

  // 6 更新参考图像块
  std::cout << "into updateReferencePatch\n";
  updateReferencePatch(feat_map, feat_map_lookup);

  double t7 = omp_get_wtime();
  std::cout << "into dumpDataForColmap\n";
  if (colmap_output_en)
    dumpDataForColmap();

  frame_count++;
  ave_total = ave_total * (frame_count - 1) / frame_count + (t7 - t1 - (t5 - t4)) / frame_count;

  // printf("[ VIO ] feat_map.size(): %zu\n", feat_map.size());
  // printf("\033[1;32m[ VIO time ]: current frame: retrieveFromVisualSparseMap time: %.6lf secs.\033[0m\n", t2 - t1);
  // printf("\033[1;32m[ VIO time ]: current frame: computeJacobianAndUpdateEKF time: %.6lf secs, comp H: %.6lf secs, ekf: %.6lf secs.\033[0m\n", t3 - t2, computeH, ekf_time);
  // printf("\033[1;32m[ VIO time ]: current frame: generateVisualMapPoints time: %.6lf secs.\033[0m\n", t4 - t3);
  // printf("\033[1;32m[ VIO time ]: current frame: updateVisualMapPoints time: %.6lf secs.\033[0m\n", t6 - t5);
  // printf("\033[1;32m[ VIO time ]: current frame: updateReferencePatch time: %.6lf secs.\033[0m\n", t7 - t6);
  // printf("\033[1;32m[ VIO time ]: current total time: %.6lf, average total time: %.6lf secs.\033[0m\n", t7 - t1 - (t5 - t4), ave_total);

  // ave_build_residual_time = ave_build_residual_time * (frame_count - 1) / frame_count + (t2 - t1) / frame_count;
  // ave_ekf_time = ave_ekf_time * (frame_count - 1) / frame_count + (t3 - t2) / frame_count;

  // cout << BLUE << "ave_build_residual_time: " << ave_build_residual_time << RESET << endl;
  // cout << BLUE << "ave_ekf_time: " << ave_ekf_time << RESET << endl;

  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m|                         VIO Time                            |\033[0m\n");
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m| %-29s | %-27zu |\033[0m\n", "Sparse Map Size", feat_map.size());
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m| %-29s | %-27s |\033[0m\n", "Algorithm Stage", "Time (secs)");
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;32m| %-29s | %-27lf |\033[0m\n", "retrieveFromVisualSparseMap", t2 - t1);
  printf("\033[1;32m| %-29s | %-27lf |\033[0m\n", "computeJacobianAndUpdateEKF", t3 - t2);
  printf("\033[1;32m| %-27s   | %-27lf |\033[0m\n", "-> computeJacobian", compute_jacobian_time);
  printf("\033[1;32m| %-27s   | %-27lf |\033[0m\n", "-> updateEKF", update_ekf_time);
  printf("\033[1;32m| %-29s | %-27lf |\033[0m\n", "generateVisualMapPoints", t4 - t3);
  printf("\033[1;32m| %-29s | %-27lf |\033[0m\n", "updateVisualMapPoints", t6 - t5);
  printf("\033[1;32m| %-29s | %-27lf |\033[0m\n", "updateReferencePatch", t7 - t6);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;32m| %-29s | %-27lf |\033[0m\n", "Current Total Time", t7 - t1 - (t5 - t4));
  printf("\033[1;32m| %-29s | %-27lf |\033[0m\n", "Average Total Time", ave_total);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");

  // std::string text = std::to_string(int(1 / (t7 - t1 - (t5 - t4)))) + " HZ";
  // cv::Point2f origin;
  // origin.x = 20;
  // origin.y = 20;
  // cv::putText(img_cp, text, origin, cv::FONT_HERSHEY_COMPLEX, 0.6, cv::Scalar(255, 255, 255), 1, 8, 0);
  // cv::imwrite("/home/chunran/Desktop/raycasting/" + std::to_string(new_frame_->id_) + ".png", img_cp);
}