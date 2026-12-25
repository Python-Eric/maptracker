# scene-0519 推理可视化结果

数据来源：`work_dirs/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune/pos_predictions.pkl`
配置：`plugin/configs/maptracker/nuscenes_oldsplit/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune.py`
场景：`scene-0519`（41 帧，local_idx 0..40）

## 图例

- 红色：divider（label=1）
- 绿色：boundary（label=2）
- 蓝色：ped_crossing（label=0）
- 橙色小车：自车位置与朝向；在竖直 BEV 中已同步旋转 90°，车头朝向行驶方向（上方）
- 标签 `D/B/P + 实例ID`：按跨帧 global_id 映射后的实例编号

## 文件

- `per_frame_pred.gif`：当前帧 BEV 推理结果时序动画（首帧为白色占位帧）
- `frame_000.png` / `frame_020.png` / `frame_040.png`：首/中/尾帧单帧结果
- `pred_merged.png`：所有帧按 ego pose 变换到最后一帧坐标系后的合并结果
- `pred_unmerged.png`：所有帧变换后按实例叠加的未合并结果
- `pred_comb.png`：merged / unmerged 并排对比
- `summary_contact_sheet.png`：多图汇总
- `pred_merged_per_frame/`：merged 版的逐帧结果和 `vis.gif`
- `pred_unmerged_per_frame/`：unmerged 版的逐帧结果和 `vis.gif`
- `validation_report.json`：自测报告，`overall_pass=true`

## 自测结果

- 场景帧数 41，`local_idx` 连续 0..40
- 每帧预测向量形状为 `(N, 20, 2)`，`N` 为 9~17，共 533 条预测
- 坐标全部落在 60m × 30m ROI 内：x `[-30.00, 30.00]`，y `[-15.00, 14.92]`
- 标签仅包含 `{0,1,2}`，分数均在 `[0,1]`
- 29 个 `(label, global_id)` 实例均跨帧复用，最长跟踪 41 帧
- `per_frame_pred.gif` 共 42 帧（1 个白色占位 + 41 帧），各帧均有彩色预测线
- GIF 每帧彩色像素数与该帧预测 polyline 总长度的相关系数为 `0.992`，帧顺序和内容一致
- 全局可视化及逐帧 PNG 均生成成功且非空，`overall_pass=true`

## 环视图拼接结果

新增 `surround/` 子目录：

- `surround_views/000.png` ... `040.png`：每帧 6 路环视相机 3×2 拼接图
  - 上排：CAM_FRONT_LEFT / CAM_FRONT / CAM_FRONT_RIGHT
  - 下排：CAM_BACK_LEFT / CAM_BACK / CAM_BACK_RIGHT
- `surround_views.gif`：41 帧环视图拼接动画
- `bev_vertical/000.png` ... `040.png`：每帧竖直朝向 BEV 推理图（宽 466 × 高 928）
  - 原始 BEV 为 `x` 轴横向、`y` 轴纵向；这里旋转为 **前向 `+x` 朝上，左侧 `+y` 朝左**（逆时针 90°）
- `bev_vertical_pred.gif`：41 帧竖直朝向 BEV 动画
- `bev_vertical_000.png` / `_020.png` / `_040.png`：竖直 BEV 关键帧静图
- `bev_with_surround_views/000.png` ... `040.png`：每帧 **左侧 6 路环视图，右侧 BEV** 的左右拼接图
- `bev_with_surround_views.gif`：41 帧环视 + 竖直 BEV 组合动画
- `bev_with_surround_views_000.png` / `_020.png` / `_040.png`：首/中/尾关键帧静图
- `surround_views_000.png` / `_020.png` / `_040.png`：首/中/尾环视图静图
- `surround_bev_contact_sheet.png`：多帧组合汇总图
- `surround_validation_report.json`：拼接结果自测报告，`overall_pass=true`

环视图拼接自测结果：

- 预测结果 41 帧与 nuScenes 场景信息 41 帧的 token 顺序完全一致
- 每帧成功加载 6 路相机图像，原始分辨率均为 1600×900
- 每帧环视拼接图 1440×540，左右组合图 1936×966，竖直 BEV 466×928
- 组合图布局为左：6 路环视图，右：竖直 BEV；BEV 前向 `+x` 向上、左侧 `+y` 向左
- 41 帧环视图、竖直 BEV 和环视+BEV 组合图全部生成
- `bev_with_surround_views.gif` 与 `bev_vertical_pred.gif` 均为 41 帧
- 每帧组合图中的右侧 BEV 部分均包含彩色预测线
- 6 个相机 tile 均包含有效图像内容
- `overall_pass=true`
