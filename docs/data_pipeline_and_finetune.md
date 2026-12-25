# MapTracker 数据加载、数据制作与微调说明

本文整理 MapTracker 当前实现中与数据相关的核心逻辑，包括：

- 纯视觉输入与数据依赖
- 关键帧、多帧时序采样
- annotation pkl 与 `map_geoms`
- 语义分割 mask GT 的生成方式
- `gt_tracks` 的自动匹配原理
- 图像 resize 与多相机分辨率适配
- stage3 微调所需的数据与配置
- 跨服务器复制数据时的最小文件集合

---

## 1. 纯视觉输入

MapTracker 当前是**纯视觉方案**，模型输入不包含 LiDAR 点云：

```python
meta = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False,
    output_format='vector')
```

模型训练时：

```python
assert points is None
```

实际使用的主要数据是：

- 6 路环视相机图像
- 相机内参 `intrinsics`
- 相机外参 `extrinsics`
- 每帧 `ego2global` 位姿
- 历史 BEV / vector memory
- 矢量地图 GT 与 tracking GT

代码中出现的 `lidar2ego_translation`、`lidar2ego_rotation`、`lidar_path` 主要是 nuScenes 坐标系定义和标定字段。当前数据生成流程把局部坐标统一到 LiDAR-centered 坐标系，但模型并不读取 LiDAR 点云。

如果自采数据没有 LiDAR，可以把 `lidar2ego` 定义为单位变换或固定虚拟参考外参，但必须保证相机外参、ego pose、地图几何和 BEV ROI 使用同一个参考坐标系。

---

## 2. 关键帧与多帧时序

### 2.1 只使用关键帧

当前训练、推理和评估都是基于 nuScenes 的**关键帧 `samples`**，不使用非关键帧 `sweeps`。

- 关键帧约 2 Hz，0.5 s 一帧；
- `tools/data_converter/nuscenes_converter.py` 只遍历 `nusc.sample`；
- 当前配置 `interval=1`，保留所有关键帧；
- `sweeps` 不参与训练和推理。

### 2.2 训练时多帧采样

当前多帧配置为：

```python
multi_frame = 5
sampling_span = 10
history_steps = 4
```

训练时，每个当前关键帧会额外加载 4 个历史关键帧：

```python
span = max(self.sampling_span, self.multi_frame)  # 10
min_idx = local_idx_curr - span

sampled_indices = np.random.choice(
    span, self.multi_frame - 1, replace=False
).tolist()
sampled_indices = sorted(sampled_indices)

local_indices_prev = [min_idx + x for x in sampled_indices]
local_indices_prev = [x if x >= 0 else 0 for x in local_indices_prev]
```

含义：

- 从当前关键帧之前的 10 个关键帧中随机选择 4 个；
- 按时间顺序排序；
- 序列前几帧如果索引小于 0，会被 clamp 到 0，可能重复使用第 0 帧；
- 每个历史帧都会重新执行 `get_sample()` 和完整 pipeline，独立读取图像、做数据增强和栅格化；
- 最终形成 `当前帧 + 4 历史帧` 的 5 帧样本。

`10` 个关键帧在 nuScenes 2 Hz 下约等于 5 秒。如果自采数据的帧率不同，需要重新调整 `sampling_span`，或先重采样到类似的 2 Hz 关键帧。

### 2.3 训练时 memory 状态

训练阶段 `MapTracker.forward_train()` 会在每次 forward 内重新初始化 memory：

```python
self.memory_bank.set_bank_size(self.mem_len)
self.memory_bank.init_memory(bs=bs)
```

然后按时间顺序处理：

1. 4 个历史帧；
2. 当前帧。

因此训练时 DataLoader 的样本顺序不需要保持场景连续，历史帧是通过索引在当前样本内直接取出的。

### 2.4 推理时时序

推理配置：

```python
samples_per_gpu = 1
shuffle = False
```

模型 `forward_test()` 按场景顺序逐帧输入：

- `local_idx == 0`：初始化 memory 和 BEV 历史缓存；
- 后续关键帧：使用模型内部缓存的历史 BEV、历史 meta 和上一帧跟踪信息；
- `test_time_history_steps = 20`：历史 buffer 最多保留最近 20 个关键帧；
- `history_steps = 4`，`mem_select_dist_ranges = [1, 5, 10, 15]`：从长历史中按 ego 距离跨度选出 4 个历史条目。

推理时只加载当前帧图像，不会重新读取历史帧图像。历史信息保存在模型内部：

- `history_bev_feats_all`
- `history_img_metas_all`
- vector memory / track query

所以推理必须：

- 按场景顺序逐帧输入；
- `batch_size = 1`；
- 不能 shuffle，不能跨场景打乱。

---

## 3. 单帧数据加载流程

核心类：

```text
plugin/datasets/base_dataset.py
plugin/datasets/nusc_dataset.py
```

配置中的数据集为：

```python
train=dict(
    type='NuscDataset',
    ann_file='./datasets/nuscenes/nuscenes_map_infos_train.pkl',
    pipeline=train_pipeline,
    matching=True,
    multi_frame=5,
    sampling_span=10,
)
```

### 3.1 初始化

`BaseMapDataset.__init__()` 会：

1. 调用 `load_annotations(ann_file)` 加载样本列表；
2. 建立 `idx2token`、`token2idx`；
3. 通过 `_set_sequence_info()` 建立 `idx2scene` 和 `scene_name2idx`；
4. 如果 `matching=True`，加载：

   ```python
   self.matching_file = ann_file[:-4] + '_gt_tracks.pkl'
   ```

5. 构造 pipeline。

### 3.2 `get_sample()`

`NuscDataset.get_sample(idx)` 负责：

- 读取样本 token、scene_name、location、sample_idx；
- 读取 ego pose 和 `lidar2ego` 标定；
- 计算当前帧的 `lidar2global`；
- 调用 `NuscMapExtractor.get_map_geom()` 获取当前 ROI 内的地图几何；
- 计算每路相机的外参、内参和 `ego2img` / `ego2cam`；
- 返回 `input_dict`，其中包含：

```text
token
img_filenames
cam_intrinsics
cam_extrinsics
ego2img
ego2cam
map_geoms
ego2global_translation
ego2global_rotation
sample_idx
scene_name
location
```

注意：`get_sample()` 此时只准备图像路径和元数据，并没有真正读取图片。图片读取在 pipeline 中完成。

### 3.3 Pipeline

#### 训练 pipeline

```python
train_pipeline = [
    VectorizeMap(...),              # 地图 GT -> 矢量折线
    RasterizeMap(...),              # 矢量地图 -> semantic_mask
    LoadMultiViewImagesFromFiles(),
    PhotoMetricDistortionMultiViewImage(),
    ResizeMultiViewImages(..., change_intrinsics=True),
    Normalize3D(...),
    PadMultiViewImages(..., size_divisor=32),
    FormatBundleMap(),
    Collect3D(keys=['img', 'vectors', 'semantic_mask'], ...)
]
```

#### 测试 pipeline

```python
test_pipeline = [
    LoadMultiViewImagesFromFiles(),
    ResizeMultiViewImages(..., change_intrinsics=True),
    Normalize3D(...),
    PadMultiViewImages(..., size_divisor=32),
    FormatBundleMap(),
    Collect3D(keys=['img'], ...)
]
```

测试 pipeline 不加载地图 GT，也不做颜色增强。

---

## 4. 语义分割 mask GT 的生成

训练使用的 `semantic_mask` **不是单独人工标注的像素级分割图**，而是由矢量地图 GT 在训练 pipeline 中在线栅格化生成。

### 4.1 输入 `map_geoms`

`get_sample()` 返回的 `map_geoms` 结构为：

```python
{
    0: [ped_crossing_LineString, ...],
    1: [divider_LineString, ...],
    2: [boundary_LineString, ...],
}
```

类别定义：

```python
cat2id = {
    'ped_crossing': 0,
    'divider': 1,
    'boundary': 2,
}
```

坐标应位于当前局部坐标系，ROI 为：

```text
x ∈ [-30, 30]
y ∈ [-15, 15]
```

### 4.2 `RasterizeMap` 参数

```python
roi_size = (60, 30)
canvas_size = (200, 100)
thickness = 3
semantic_mask = True
```

输出：

```text
semantic_mask shape = (3, 100, 200)
resolution = 0.3 m/pixel
```

### 4.3 栅格化过程

坐标转换等价于：

```text
u = x * (200 / 60) + 100
v = y * (100 / 30) + 50
```

即：

- 将 60m × 30m ROI 映射到 200 × 100 画布；
- 每个像素约 0.3m；
- 每个类别单独一个通道；
- 每个通道是二值语义 mask。

不同类别的绘制方式：

- `ped_crossing`，label=0：轮廓内部填充：

  ```python
  fill_poly = True
  cv2.fillPoly(...)
  ```

- `divider`，label=1：折线绘制：

  ```python
  cv2.polylines(..., thickness=3)
  ```

- `boundary`，label=2：折线绘制：

  ```python
  cv2.polylines(..., thickness=3)
  ```

如果 `map_geoms` 中出现 `Polygon`，代码也支持用 PIL 多边形填充；但当前 nuScenes 提取结果主要是 `LineString`。

### 4.4 训练时的翻转

`MapTracker.forward_train()` 中：

```python
gt_semantic = torch.flip(semantic_mask, [2])
```

训练时对高度方向做一次翻转，以对齐 BEV feature 坐标方向。

### 4.5 分割头监督

`MapSegHead` 将 BEV feature 从 `100×50` 上采样到 `200×100`，与 `semantic_mask` 做监督：

```python
loss_seg = MaskFocalLoss(...)
loss_dice = MaskDiceLoss(...)
```

### 4.6 语义 mask 与 tracking mask 的区别

- `semantic_mask`：训练分割头用，按类别合并，形状 `(3, 100, 200)`；
- `prepare_gt_tracks.py` 中的临时 mask：每个实例单独一张，用于计算帧间 IoU 和匹配，不用于训练分割损失。

---

## 5. `gt_tracks` 的自动生成与匹配

`gt_tracks` 是当前多帧训练配置所需的时间对应关系，尤其用于 stage3 的 tracking/memory 分支。

生成脚本：

```bash
python tools/tracking/prepare_gt_tracks.py [config] --out-dir tracking_gts/nuscenes
```

输出文件路径由以下代码决定：

```python
track_gt_path = ann_file[:-4] + '_gt_tracks.pkl'
```

例如：

```text
nuscenes_map_infos_train.pkl
  -> nuscenes_map_infos_train_gt_tracks.pkl

nuscenes_map_infos_val.pkl
  -> nuscenes_map_infos_val_gt_tracks.pkl
```

注意：`--out-dir` 只控制可选可视化图片/GIF 的输出位置（配合 `--visualize` 使用）；实际生成的 `*_gt_tracks.pkl` 是写在 `cfg.match_config.ann_file` 同目录下，而不是写在 `--out-dir` 中。

### 5.1 匹配核心

匹配核心是：

> 先通过 ego pose 把前一帧地图元素对齐到当前帧，再对同类别实例栅格化为 mask，计算 IoU，用匈牙利算法做一对一匹配，最后沿时间传播全局实例 ID。

#### 步骤 1：帧间坐标对齐

对于相邻两帧，计算 `prev -> curr` 的变换矩阵：

```python
prev2curr_matrix = curr_g2e_matrix @ prev_e2g_matrix
```

然后把前一帧矢量变换到当前帧坐标系：

```python
transformed_vecs = prev2curr_matrix @ denormed_vecs
```

#### 步骤 2：实例栅格化

对前一帧和当前帧的每个实例分别画 mask：

- `ped_crossing`：多边形填充；
- `divider` / `boundary`：折线栅格化；
- 面积过小的 mask 会做一次膨胀。

#### 步骤 3：mask IoU 与匈牙利匹配

对同类别实例计算：

```python
iou = _mask_iou(prev_mask, curr_mask)
```

构造 cost：

```python
cost[i, j] = -iou
```

然后：

```python
row_ind, col_ind = linear_sum_assignment(cost)
```

只保留：

```python
if -cost[i, j] > thresh:
    ...
```

当前阈值：

```python
thresh = 0.01
```

匹配条件可以概括为：

```text
同类别 + ego-pose 对齐后 + 实例 mask IoU > 0.01
```

匈牙利算法保证同一帧内是一对一匹配。

#### 步骤 4：全局 ID 传播

`assign_global_ids()` 按场景时间顺序：

1. 第一帧所有实例分配新的 global ID；
2. 后续帧中：
   - 如果当前实例匹配到上一帧实例，继承其 global ID；
   - 如果没有匹配上，分配新 ID；
3. ID 按类别分别编号：

   ```python
   global_map_index = {
       0: 0,
       1: 0,
       2: 0,
   }
   ```

因此唯一标识一个实例的是：

```text
(label, global_id)
```

### 5.2 输出结构

```python
{
    'scene-0003': {
        'sample_ids': [0, 1, 2, ...],
        'instance_ids': [
            {
                0: {0: 0, 1: 1},
                1: {0: 2},
                2: {0: 3},
            },
            {
                0: {0: 0},
                1: {0: 2},
                2: {0: 3},
            },
            ...
        ]
    }
}
```

每一帧的结构为：

```python
instance_ids[t][label][local_instance_index] = global_id
```

例如：

```python
instance_ids[5][1][3] = 12
```

表示：

> 第 5 帧中，类别 1 的第 3 个局部实例对应全局实例 ID 12。

### 5.3 匹配的用途

- 训练 stage3：计算相邻帧 GT 匹配、生成 track query 训练目标、训练 vector memory；
- C-mAP 评估：验证预测全局 ID 的时序一致性；
- 推理：不使用 `gt_tracks`。

### 5.4 局限性

- 只做相邻帧匹配，中间漏帧后可能断开；
- 依赖 ego pose、矢量地图 GT、ROI 和类别一致；
- IoU 阈值较宽松，交叉口或密集区域可能误匹配；
- 是自动生成的伪 GT tracking，不是人工校正结果；
- 文档建议在训练机器上生成，避免不同机器上的 Shapely 行为差异。

---

## 6. 图像 resize 与多相机分辨率适配

### 6.1 当前 resize 逻辑

当前配置：

```python
img_h = 480
img_w = 800
img_size = (480, 800)
```

`ResizeMultiViewImages` 对每路相机分别执行：

```python
tmp, scaleW, scaleH = mmcv.imresize(
    img,
    (target_w, target_h),
    return_scale=True,
)
```

然后同步更新该相机的内参和投影矩阵：

```python
K' = diag(scaleW, scaleH, 1) @ K
ego2img' = diag(scaleW, scaleH, 1, 1) @ ego2img
```

配置需要：

```python
change_intrinsics=True
```

### 6.2 当前代码支持原始分辨率不一致

支持。原因：

- `LoadMultiViewImagesFromFiles` 逐张读取图像，`img_shape` 是列表；
- `ResizeMultiViewImages` 逐张处理并分别更新每路相机内参；
- 直到 `FormatBundleMap` 才 `np.stack` 成 batch tensor。

因此：

```text
前视 8M 原始分辨率
+ 环视 2M 原始分辨率
+ 各自正确的内参
```

可以正常进入当前 pipeline，只要 resize 后尺寸一致。

### 6.3 必须满足的约束

1. **resize 后所有相机尺寸必须一致**  
   `BEVFormerEncoder.point_sampling()` 使用：

   ```python
   reference_points_cam[..., 0] /= img_metas[0]['img_shape'][0][1]
   reference_points_cam[..., 1] /= img_metas[0]['img_shape'][0][0]
   ```

   因此当前实现假定所有相机 resize 后的 shape 相同。

2. **每路相机内参必须对应其原始图像分辨率**  
   代码不会验证 `K` 是否和原图匹配，只会按 `scaleW/scaleH` 缩放。

3. **最好保证 resize 后尺寸能被 32 整除**  
   当前 `PadMultiViewImages` 配置：

   ```python
   dict(type='PadMultiViewImages', size_divisor=32)
   ```

   且没有设置 `change_intrinsics=True`。如果尺寸不是 32 的倍数，pad 之后可能造成内参/投影不一致。

4. **所有图像通道数一致**  
   当前 `LoadMultiViewImagesFromFiles` 根据第一张图推断 `num_channels`，后续还要 `np.stack`，因此不能混用 1/3/4 通道图像。

### 6.4 前视 8M + 环视 2M 的建议

如果都是 16:9（如 3840×2160 和 1920×1080）：

#### 方案 A：保持预训练尺寸

```python
img_h = 480
img_w = 800
```

优点：和预训练模型最接近，显存小。  
缺点：8M 前视细节基本被降采样。

#### 方案 B：精确 16:9 高分辨率

```python
img_h = 576
img_w = 1024
```

优点：精确 16:9，576 和 1024 都是 32 的倍数，保留更多前视细节。  
缺点：计算量增加，需要微调适应。

#### 方案 C：接近 16:9 的折中

```python
img_h = 448
img_w = 800
```

优点：接近 16:9，尺寸能被 32 整除，计算量变化不大。

如果前视和环视长宽比不同，当前代码会直接拉伸；若要严格保持比例，需要在离线数据制作或自定义 pipeline 中做 crop / letterbox，并同步更新 `K` 和 `ego2img`。

---

## 7. stage3 微调所需数据与配置

### 7.1 为什么从 stage3 开始

三阶段训练：

- stage1：BEV 预训练；
- stage2：冻结 BEV，warmup vector/memory；
- stage3：BEV、vector head、tracking memory 联合训练。

如果已有 stage3 权重，自采数据微调直接从 stage3 开始即可，不需要重新做 stage1/stage2。

### 7.2 加载权重

使用：

```python
load_from = '.../stage3/latest.pth'
```

不要使用 `resume_from` 来换数据集微调。`resume_from` 会恢复 optimizer、iteration、epoch 等状态。

另外可关闭外部 ImageNet 权重加载：

```python
model.backbone.img_backbone.pretrained = None
```

### 7.3 stage3 训练必需数据

当前 stage3 配置：

```python
matching = True
multi_frame = 5
sampling_span = 10
use_memory = True
mem_warmup_iters = -1
freeze_bev = False
```

因此训练集必须提供：

```text
nuscenes_map_infos_train.pkl
nuscenes_map_infos_train_gt_tracks.pkl
```

补充：当前 stage1 和 stage2 的训练配置同样设置了 `matching=True`、`multi_frame=5`，因此它们也会触发 `*_gt_tracks.pkl` 的存在性检查；stage3 则还会实际使用这些匹配信息做跟踪/记忆分支监督。

`nuscenes_map_infos_val.pkl` 用于验证；普通验证 mAP 不要求 `val_gt_tracks`，C-MAP 才需要：

```text
nuscenes_map_infos_val_gt_tracks.pkl
```

### 7.4 `gt_tracks` 为什么训练时必须有

训练时 `MapTracker.forward_train()` 会使用：

```python
gt_cur2prev, gt_prev2cur = self.get_two_frame_matching(
    local2global_prev, local2global_next, gts_prev, gts_next
)
```

以及：

```python
track_query_info = self.prepare_track_queries_and_targets(
    gts_next, ..., gt_cur2prev, gt_prev2cur, ...
)
```

因此 `gt_tracks` 不是只给 C-MAP 评估用的，而是 stage3 的跟踪监督数据。

如果训练集配置 `matching=True` 但没有文件，`BaseMapDataset.__init__()` 会直接 assert 失败。

### 7.5 自采数据微调注意事项

需要保证：

- 6 路相机及各自内外参；
- 每帧 ego pose；
- 三类地图矢量 GT：`ped_crossing`、`divider`、`boundary`；
- 每帧局部 ROI 内的 `map_geoms`；
- 场景连续性和关键帧顺序；
- 对应的 `gt_tracks`；
- train / val 按完整场景划分。

如果地图类别、ROI 或 BEV 分辨率改变，需要同步修改：

```python
cat2id
num_class
roi_size
bev_h / bev_w
pc_range
canvas_size
```

如果类别数或 ROI 改变，可能需要部分加载权重或修改 head。

---

## 8. 推理、评估与训练的文件需求

| 任务 | `map_infos_train.pkl` | `map_infos_val.pkl` | `train_gt_tracks.pkl` | `val_gt_tracks.pkl` |
|---|---:|---:|---:|---:|
| 推理 | 否 | 是 | 否 | 否 |
| 普通 val mAP | 否 | 是 | 否 | 否 |
| stage3 训练 | 是 | 是 | 是 | 否 |
| C-MAP 评估 | 否 | 是 | 否 | 是 |

推理时虽然不需要 `gt_tracks`，但当前 `NuscDataset.get_sample()` 仍会调用 `NuscMapExtractor`，所以 `maps/` 目录仍然需要存在。

---

## 9. 跨服务器复制数据的最小集合（old split）

如果另一台服务器已经有完整 nuScenes 数据集，只需要复制 MapTracker 生成的 pkl，不需要复制整个 `datasets/nuscenes`。

### 只做推理/普通 mAP

```text
nuscenes_map_infos_val.pkl
```

### old split stage3 训练

```text
nuscenes_map_infos_train.pkl
nuscenes_map_infos_val.pkl
nuscenes_map_infos_train_gt_tracks.pkl
```

### old split C-MAP

```text
nuscenes_map_infos_val.pkl
nuscenes_map_infos_val_gt_tracks.pkl
```

### 不需要复制

```text
samples/
sweeps/
v1.0-trainval/
can_bus/
nuscenes_infos_temporal_*.pkl
nuscenes_infos_train.pkl
nuscenes_infos_val.pkl
nuscenes_dbinfos_train.pkl
nuscenes_gt_database/
*_newsplit.pkl
```

注意：

- `nuscenes_map_infos_*.pkl` 中的图片路径通常是相对路径，例如：

  ```text
  ./datasets/nuscenes/samples/CAM_FRONT/...
  ```

- 目标服务器最好保持：

  ```text
  maptracker/datasets/nuscenes -> /path/to/nuscenes
  ```

- 如果路径不同，需要修改配置中的 `data_root`，或重新处理 pkl 中的图像路径。

---

## 10. 常见坑

1. **训练时缺少 `*_gt_tracks.pkl`**  
   `matching=True` 时数据集初始化会失败。

2. **把 `multi_frame=True` 和 `matching=False` 混用**  
   当前 `BaseMapDataset.__getitem__()` 在多帧分支中会访问 `scene_matching_info`，训练 stage3 应保持 `matching=True`。

3. **只改图片尺寸，不改内参**  
   `ResizeMultiViewImages` 只有在 `change_intrinsics=True` 时才更新 `K` 和 `ego2img`。

4. **让不同相机 resize 后尺寸不同**  
   当前 BEVFormer encoder 使用 `img_metas[0]['img_shape']`，要求所有相机最终 shape 一致。

5. **目标尺寸不是 32 的倍数**  
   可能触发 `PadMultiViewImages`，而当前 padding 配置没有更新内参。

6. **`gt_tracks` 与 `map_infos` 不对应**  
   修改了 ROI、类别或 `map_geoms` 后，需要重新生成 `gt_tracks`。

7. **把 `val_gt_tracks.pkl` 当成普通验证必需文件**  
   普通 mAP 推理/评估不需要它，只有 C-MAP 需要。

8. **误解 `gt_tracks` 的来源**  
   它是由矢量地图 GT + ego pose + mask IoU 自动生成的 pseudo-GT，不是模型预测结果，也不是人工逐帧标注。
