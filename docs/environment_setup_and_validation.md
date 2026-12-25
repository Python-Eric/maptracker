# MapTracker 环境配置、问题记录与验证结果

本文记录当前机器上 MapTracker 的环境配置、运行过程中遇到的问题及处理方式，以及评估、推理和可视化的验证结果。

相关数据逻辑说明见：

```text
docs/data_pipeline_and_finetune.md
```

---

## 1. 运行环境

### 1.1 工程与路径

```text
工程目录：/home/wyh/project/End2end/maptracker
数据集：  datasets/nuscenes -> /Data01/nuscenes
```

当前目录布局：

```text
datasets/nuscenes -> /Data01/nuscenes
```

其中 nuScenes 原始数据主要位于 `/Data01/nuscenes` 和 `/Data02/nuscenes`，部分目录为软链接：

```text
/Data01/nuscenes/samples        -> /Data02/nuscenes/samples
/Data01/nuscenes/maps           -> /Data02/nuscenes/maps
/Data01/nuscenes/v1.0-trainval  -> /Data02/nuscenes/v1.0-trainval
/Data01/nuscenes/can_bus        -> /Data02/nuscenes/can_bus
```

当前已生成的 old/new split 信息文件位于：

```text
/Data01/nuscenes/nuscenes_map_infos_train.pkl
/Data01/nuscenes/nuscenes_map_infos_val.pkl
/Data01/nuscenes/nuscenes_map_infos_train_newsplit.pkl
/Data01/nuscenes/nuscenes_map_infos_val_newsplit.pkl
```

### 1.2 Conda 环境

使用环境：

```text
/home/wyh/anaconda3/envs/maptracker
```

核心版本：

| 组件 | 版本 |
|---|---|
| Python | 3.8.19 |
| PyTorch | 1.8.0+cu111 |
| CUDA | 11.1 |
| mmcv | 1.6.0 |
| mmdet | 2.24.0 |
| mmdet3d | 1.0.0rc5 |

当前机器上可见 2 张 GPU：

```text
torch.cuda.is_available() = True
torch.cuda.device_count() = 2
```

激活环境可以使用：

```bash
source /home/wyh/anaconda3/etc/profile.d/conda.sh
conda activate maptracker
```

也可以直接使用环境中的 Python：

```bash
/home/wyh/anaconda3/envs/maptracker/bin/python ...
```

### 1.3 预训练权重

old split stage3 权重：

```text
work_dirs/pretrained_ckpts/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune/latest.pth
```

文件大小约 823 MB。

new split stage3 权重也存在于对应目录：

```text
work_dirs/pretrained_ckpts/maptracker_nusc_newsplit_5frame_span10_stage3_joint_finetune/latest.pth
```

已有的推理结果文件：

```text
work_dirs/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune/pos_predictions.pkl
work_dirs/maptracker_nusc_newsplit_5frame_span10_stage3_joint_finetune/pos_predictions.pkl
```

---

## 2. 遇到的环境与运行问题

### 2.1 评估速度优化

原始评估流程中包含较多的逐样本 Python 循环和 Shapely 插值，评估速度较慢。参考 `Metoak_Sparse` 的实现后，对评估相关代码进行了优化，主要涉及：

```text
plugin/datasets/evaluation/distance.py
plugin/datasets/evaluation/vector_eval.py
```

主要改动：

- `distance.py`：
  - 增加 CUDA 设备控制；
  - 在 `chamfer_distance_batch` 中增加 GPU float64 Chamfer 计算路径；
- `vector_eval.py`：
  - 增加 numpy 版本的轨迹插值 `interp_line_numpy`；
  - 自动选择 GPU 设备；
  - GPU 评估路径强制 `n_workers=0`，避免多进程和 CUDA 初始化冲突；
  - 修复 CPU multiprocessing 下的对象可序列化问题；
  - 动态计算 `mAP_normal` 的分母。

GPU 评估日志中可以看到：

```text
gpu_device=0 n_workers=0
using GPU 0 for chamfer matching, single process (n_workers=0)
```

### 2.2 优化前后指标一致性

使用同一份 `pos_predictions.pkl` 对比优化前后结果，评估指标保持一致。

#### old split

| 项目 | 优化前日志 | 优化后日志 |
|---|---|---|
| mAP | 0.760864 | 0.7609 |
| ped_crossing | 0.8004 | 0.800358 |
| divider | 0.7416 | 0.741601 |
| boundary | 0.7406 | 0.740632 |
| 总耗时 | 752.8 s | 150.4 s |

对应日志：

```text
/tmp/maptracker_fast_eval_old.log
/tmp/maptracker_opt_eval_old.log
```

#### new split

| 项目 | 优化前日志 | 优化后日志 |
|---|---|---|
| mAP | 0.403312 | 0.4033 |
| ped_crossing | 0.4585 | 0.458492 |
| divider | 0.3009 | 0.300880 |
| boundary | 0.4506 | 0.450566 |
| 总耗时 | 729.4 s | 187.2 s |

对应日志：

```text
/tmp/maptracker_fast_eval_new.log
/tmp/maptracker_opt_eval_new.log
```

说明：new split 的样本数和 GT 复杂度与 old split 不同，绝对耗时高于 old split；优化后结果与优化前在数值上保持一致。

### 2.3 `imageio` 写 MP4 失败，改为 GIF 回退

在可视化脚本中尝试：

```python
imageio.mimsave(output_path, images, format='MP4', fps=10)
```

当前环境没有可用的 MP4/ffmpeg writer，报错：

```text
TypeError: write() got an unexpected keyword argument 'fps'
```

修改涉及：

```text
tools/visualization/vis_per_frame.py
tools/visualization/vis_global.py
```

处理方式：

1. 优先尝试 MP4；
2. 失败时删除可能残留的空 MP4 文件；
3. 回退到 GIF：

   ```python
   imageio.mimsave(gif_path, images, format='GIF', fps=fps)
   ```

   如果当前 imageio 版本不支持 `fps` 参数，则使用：

   ```python
   imageio.mimsave(gif_path, images, format='GIF', duration=1.0 / fps)
   ```

另外修复了初始失败后遗留 8 字节空 `.mp4` 文件的问题。

### 2.4 可视化自检时相关性检查指标错误

第一次自检时，用“每帧预测数量”和“彩色像素数量”计算相关性，得到约 `0.16`，原因是彩色像素数量主要取决于折线长度，而不是预测条数。

修正为：

```text
每帧 polyline 总长度
  vs
每帧彩色像素数
```

修正后相关系数为：

```text
0.992
```

并写入 `validation_report.json`。

### 2.5 竖直 BEV 自车图标方向不正确

最初竖直 BEV 中的自车图标仍然是左右朝向。原因是 `resources/car-orange.png` 原始图片是横向的，而 BEV 旋转后车头需要朝上。

修复方式：

```python
car_img.rotate(90, expand=True)
```

修复后自车图标与 BEV 方向一致：前向 `+x` 向上，左侧 `+y` 向左。

### 2.6 `vis_global.py` 逐帧可视化较慢

`tools/visualization/vis_global.py` 在开启 `--per_frame_result 1` 时会逐帧生成大量 PNG 和 GIF，耗时约 2~4 分钟。

处理方式：

- 对只关心全局 BEV 结果的推理脚本，使用：

  ```bash
  --per_frame_result 0
  ```

- 需要逐帧结果时再单独运行完整可视化；
- 后台运行时确认进程退出码为 0。

### 2.7 推理时避免重复加载 ResNet 预训练权重

模型加载 checkpoint 时，配置中的 ResNet 仍会尝试初始化 `open-mmlab://detectron2/resnet50_caffe` 权重，日志中会看到额外的 ResNet 预训练初始化信息。

在单场景推理脚本中增加：

```python
cfg.model.pretrained = None
```

避免在已经加载完整 stage3 checkpoint 的情况下再次触发外部预训练权重加载。

### 2.8 临时可视化脚本移入工程

最早的环视图+BEV 拼接脚本在 `/tmp/make_surround_v2.py`，已整理为：

```text
tools/visualization/vis_surround_vertical.py
```

并修改根目录解析方式：

```python
ROOT = Path(__file__).resolve().parents[2]
```

临时脚本已移除，工程内版本已重新运行验证。

---

## 3. old split 评估验证结果

old split 验证集样本数：

```text
6019 samples
```

评估阈值：

```text
Chamfer thresholds: [0.5, 1.0, 1.5]
```

### 3.1 优化后完整结果

窗口大小约 107.10 s，整体运行约 150.4 s：

| 类别 | num_preds | num_gts | AP@0.5 | AP@1.0 | AP@1.5 | AP |
|---|---:|---:|---:|---:|---:|---:|
| ped_crossing | 182835 | 6922 | 0.6595 | 0.8420 | 0.8997 | 0.8004 |
| divider | 302260 | 27332 | 0.6350 | 0.7637 | 0.8260 | 0.7416 |
| boundary | 164667 | 21050 | 0.5911 | 0.7793 | 0.8515 | 0.7406 |

汇总：

```text
mAP_normal = 0.7609
```

### 3.2 验证结论

- 优化后 old split 评估指标与优化前一致；
- 评估耗时从约 753 s 降低到约 150 s；
- 没有因为 GPU 加速改变匹配结果或 mAP 数值。

---

## 4. new split 评估验证结果

new split 验证集样本数：

```text
5981 samples
```

评估阈值同样为：

```text
[0.5, 1.0, 1.5]
```

### 4.1 优化后完整结果

窗口约 142.32 s，整体运行约 187.2 s：

| 类别 | num_preds | num_gts | AP@0.5 | AP@1.0 | AP@1.5 | AP |
|---|---:|---:|---:|---:|---:|---:|
| ped_crossing | 117072 | 8097 | 0.2106 | 0.5293 | 0.6356 | 0.4585 |
| divider | 254527 | 29071 | 0.1576 | 0.3208 | 0.4242 | 0.3009 |
| boundary | 268094 | 19311 | 0.2107 | 0.4747 | 0.6663 | 0.4506 |

汇总：

```text
mAP_normal = 0.4033
```

### 4.2 验证结论

- new split 优化后结果与优化前一致；
- 评估耗时从约 729 s 降低到约 187 s；
- new split mAP 明显低于 old split，和公开结果表的趋势一致。

---

## 5. 单场景推理验证：scene-0519

### 5.1 推理脚本

脚本：

```text
tools/infer_scene_global_bev.py
```

默认配置和权重点：

```text
config:
  plugin/configs/maptracker/nuscenes_oldsplit/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune.py

checkpoint:
  work_dirs/pretrained_ckpts/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune/latest.pth
```

推理流程：

1. 构建 `cfg.data.test` 数据集；
2. 过滤出 `scene-0519` 的 41 个样本；
3. 使用 `DataLoader(batch_size=1, shuffle=False)` 按场景顺序推理；
4. 将 `pos_results` 中的归一化坐标反归一化到米制坐标；
5. 保存 `pos_predictions_infer.pkl`；
6. 调用 `tools/visualization/vis_global.py` 生成全局 BEV 图；
7. 输出 `inference_summary.json`。

### 5.2 推理结果

对应文件：

```text
infer_results/scene-0519/inference_summary.json
```

核心结果：

```json
{
  "scene": "scene-0519",
  "num_frames": 41,
  "local_idx_contiguous": true,
  "total_predictions": 533,
  "mean_predictions_per_frame": 13.0,
  "unique_label_global_id_pairs": 29,
  "inference_seconds": 18.92,
  "overall_pass": true
}
```

关键检查：

- 41 帧；
- `local_idx` 连续 `0..40`；
- 总预测数 533；
- 平均每帧 13 条；
- 29 个 `(label, global_id)` 实例对；
- 推理耗时 18.92 s；
- 全局可视化文件存在且非空；
- `overall_pass=true`。

### 5.3 与已有 `pos_predictions.pkl` 对比

将新推理结果：

```text
infer_results/scene-0519/pos_predictions_infer.pkl
```

与此前保存的：

```text
work_dirs/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune/pos_predictions.pkl
```

做逐帧对比，结果：

- token 顺序一致；
- 每帧标签数量一致；
- `labels` 和 `global_ids` 一致；
- 矢量坐标最大差值：

```text
max vector diff = 0
```

说明当前推理脚本与原本评估结果生成流程一致。

### 5.4 输出文件

```text
infer_results/scene-0519/pos_predictions_infer.pkl
infer_results/scene-0519/inference_summary.json
infer_results/scene-0519/global_bev_merged.png
infer_results/scene-0519/global_bev_unmerged.png
infer_results/scene-0519/global_bev_comb.png
infer_results/scene-0519/pred_merged.png
infer_results/scene-0519/pred_unmerged.png
infer_results/scene-0519/pred_comb.png
```

---

## 6. 可视化验证结果

验证场景：

```text
scene-0519
frames = 41
```

### 6.1 逐帧/全局 BEV 可视化

目录：

```text
vis_results/scene-0519/
```

报告：

```text
vis_results/scene-0519/validation_report.json
```

关键验证项：

- 41 帧，`local_idx` 连续；
- 每帧预测向量形状有效，每帧预测数 `9/13/17`（min/mean/max）；
- 坐标全部在 60m × 30m ROI 内：
  - x: `[-30.00, 30.00]`
  - y: `[-15.00, 14.92]`
- 标签为 `{0,1,2}`；
- 分数在 `[0,1]`；
- `global_id` 非负；
- 29 个 tracked ID 全部在至少 2 帧中出现，最大跨帧长度 41；
- `per_frame_pred.gif` 共 42 帧（1 个白色占位帧 + 41 帧预测）；
- 所有 GIF 帧 shape 一致：`466×928`；
- 每帧均有彩色预测线；
- 彩色像素数与 polyline 总长度相关系数 `0.992`；
- `pred_merged.png` / `pred_unmerged.png` / `pred_comb.png` 均存在；
- `pred_merged_per_frame/` 和 `pred_unmerged_per_frame/` 各 41 张 PNG；
- `overall_pass=true`。

### 6.2 环视图和竖直 BEV 拼接

目录：

```text
vis_results/scene-0519/surround/
```

报告：

```text
vis_results/scene-0519/surround/surround_validation_report.json
```

拼接布局：

- 环视图：2 行 × 3 列
  - 上排：`CAM_FRONT_LEFT / CAM_FRONT / CAM_FRONT_RIGHT`
  - 下排：`CAM_BACK_LEFT / CAM_BACK / CAM_BACK_RIGHT`
- 组合图：左侧环视图，右侧竖直 BEV
- 竖直 BEV 方向：前向 `+x` 朝上，左侧 `+y` 朝左

关键验证项：

- 预测结果 41 帧与场景信息 41 帧 token 顺序一致；
- 每帧成功加载 6 路相机图像，原始分辨率 `1600×900`；
- 环视拼接图尺寸：`1440×540`；
- 竖直 BEV 尺寸：宽 466 × 高 928；
- 左右组合图尺寸：`1936×966`；
- 41 帧环视图、竖直 BEV、组合图均生成；
- `bev_with_surround_views.gif` 和 `bev_vertical_pred.gif` 均为 41 帧；
- 每帧组合图右侧 BEV 均包含彩色预测线；
- 6 个相机 tile 均包含有效图像；
- `overall_pass=true`。

相关文件：

```text
vis_results/scene-0519/surround/surround_views/
vis_results/scene-0519/surround/surround_views.gif
vis_results/scene-0519/surround/bev_vertical/
vis_results/scene-0519/surround/bev_vertical_pred.gif
vis_results/scene-0519/surround/bev_with_surround_views/
vis_results/scene-0519/surround/bev_with_surround_views.gif
vis_results/scene-0519/surround/surround_validation_report.json
```

---

## 7. 当前验证范围

本次验证主要包括：

- 预训练 stage3 权重的 old/new split 评估；
- 评估优化前后的指标一致性和耗时对比；
- old split 单场景推理；
- 推理结果与原有 `pos_predictions.pkl` 的一致性对比；
- 单帧 BEV、全局 merged/unmerged BEV 可视化；
- 6 路环视图拼接与竖直 BEV 方向修正；
- 可视化结果自检。

本次没有在本文档中记录完整的训练过程验证结果；训练相关数据准备和配置说明见：

```text
docs/data_pipeline_and_finetune.md
```

---

## 8. 相关修改与生成文件

修改的代码文件：

```text
plugin/datasets/evaluation/distance.py
plugin/datasets/evaluation/vector_eval.py
tools/visualization/vis_global.py
tools/visualization/vis_per_frame.py
```

新增工具：

```text
tools/infer_scene_global_bev.py
tools/visualization/vis_surround_vertical.py
```

生成的可视化结果：

```text
vis_results/scene-0519/
vis_results/scene-0519/surround/
```

生成的推理结果：

```text
infer_results/scene-0519/
```
