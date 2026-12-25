import json, pickle
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SCENE = 'scene-0519'
OUT = ROOT / 'vis_results' / SCENE
SUP = OUT / 'surround'
SURR_DIR = SUP / 'surround_views'
COMB_DIR = SUP / 'bev_with_surround_views'
BEV_DIR = SUP / 'bev_vertical'
COMB_DIR.mkdir(parents=True, exist_ok=True)
BEV_DIR.mkdir(parents=True, exist_ok=True)

PRED = ROOT / 'work_dirs/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune/pos_predictions.pkl'
INFOS = ROOT / 'datasets/nuscenes/nuscenes_map_infos_val.pkl'

roi_size = np.array([60.0, 30.0])
origin = np.array([-30.0, -15.0])

font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
font_label = ImageFont.truetype(font_path, 22)
font_title = ImageFont.truetype(font_path, 26)
font_small = ImageFont.truetype(font_path, 16)

preds = pickle.load(open(PRED, 'rb'))
pred_frames = sorted([x for x in preds if x['scene_name'] == SCENE], key=lambda x: x['local_idx'])
infos = pickle.load(open(INFOS, 'rb'))
info_frames = sorted([x for x in infos if x.get('scene_name') == SCENE], key=lambda x: x['sample_idx'])
assert [f['meta']['token'] for f in pred_frames] == [f['token'] for f in info_frames]

g2l_id_mapping = {}
label_ins_counter = {0: 0, 1: 0, 2: 0}
COLORS = {0: 'b', 1: 'r', 2: 'g'}
TEXTS = {0: 'P', 1: 'D', 2: 'B'}

def make_id_info_and_vectors(pred):
    vectors = np.asarray(pred['vectors'], dtype=np.float64)
    if len(vectors):
        vectors = vectors.reshape(len(vectors), 20, 2)
        if np.abs(vectors).max() <= 1:
            vectors = vectors * roi_size + origin
    else:
        vectors = np.zeros((0, 20, 2), dtype=np.float64)
    labels = np.asarray(pred['labels'])
    global_ids = np.asarray(pred['global_ids'])
    per_label = defaultdict(list)
    for ins_idx in range(len(vectors)):
        label = int(labels[ins_idx])
        global_id = int(global_ids[ins_idx])
        if global_id not in g2l_id_mapping:
            local_idx = label_ins_counter[label]
            g2l_id_mapping[global_id] = (label, local_idx)
            label_ins_counter[label] += 1
        else:
            if label == g2l_id_mapping[global_id][0]:
                local_idx = g2l_id_mapping[global_id][1]
            else:
                local_idx = label_ins_counter[label]
                g2l_id_mapping[global_id] = (label, local_idx)
                label_ins_counter[label] += 1
        per_label[label].append((vectors[ins_idx], global_id, local_idx))
    curr_vectors = defaultdict(list)
    id_info = {}
    for label, results in per_label.items():
        curr_vectors[label] = np.stack([r[0] for r in results], axis=0)
        id_info[label] = {idx: ins[2] for idx, ins in enumerate(results)}
    return curr_vectors, id_info

def render_vertical_bev(curr_vectors, id_info, out_path):
    """Render BEV with +x (forward, 60m) vertical/up and +y (left, 30m) horizontal/left.
    This is a 90-degree CCW rotation of the original (x right, y up) view.
    Text labels are rendered upright in the new coordinate system.
    """
    fig = plt.figure(figsize=(roi_size[1], roi_size[0]))  # width=30in, height=60in, dpi=20
    # horizontal = -y in [-15,15]; vertical = +x in [-30,30]
    plt.xlim(-roi_size[1] / 2, roi_size[1] / 2)
    plt.ylim(-roi_size[0] / 2, roi_size[0] / 2)
    plt.axis('off')
    plt.autoscale(False)
    car_img = Image.open('resources/car-orange.png')
    # Original car icon points along +x (right). After rotating BEV 90 deg CCW
    # (forward +x becomes up), rotate the icon 90 deg CCW as well so the car
    # points upward along the driving direction.
    car_img = car_img.rotate(90, expand=True)
    plt.imshow(car_img, extent=[-2.0, 2.0, -2.2, 2.2])
    for label, vecs in curr_vectors.items():
        color = COLORS[label]
        label_text = TEXTS[label]
        if len(vecs) == 0:
            continue
        for vec_idx, vec in enumerate(vecs):
            pts = vec[:, :2]
            x = np.array([pt[0] for pt in pts])  # forward
            y = np.array([pt[1] for pt in pts])  # left
            # rotate CCW: horizontal->-y, vertical->x
            hx = -y
            vy = x
            plt.plot(hx, vy, 'o-', color=color, linewidth=25, markersize=20, alpha=0.75)
            vec_id = id_info[label][vec_idx]
            mid_idx = len(hx) // 2
            # shift label away from ROI borders
            if -roi_size[1] / 2 <= hx[mid_idx] < -roi_size[1] / 2 + 2:
                text_h = hx[mid_idx] + 2
            elif roi_size[1] / 2 - 2 < hx[mid_idx] <= roi_size[1] / 2:
                text_h = hx[mid_idx] - 2
            else:
                text_h = hx[mid_idx]
            if -roi_size[0] / 2 <= vy[mid_idx] < -roi_size[0] / 2 + 4:
                text_v = vy[mid_idx] + 4
            elif roi_size[0] / 2 - 4 < vy[mid_idx] <= roi_size[0] / 2:
                text_v = vy[mid_idx] - 4
            else:
                text_v = vy[mid_idx]
            plt.text(text_h, text_v, f'{label_text}{vec_id}', fontsize=80, color=color)
    tmp = Path('/tmp/temp_vertical_bev.png')
    plt.savefig(tmp, bbox_inches='tight', transparent=False, dpi=20)
    plt.clf(); plt.close(fig)
    im = Image.open(tmp).convert('RGB')
    im.save(out_path)
    return im

def make_side_by_side(frame_idx, surround_img, bev_vertical_img):
    """Left: 6-camera surround collage; right: vertical BEV prediction."""
    header_h = 42
    gap = 20
    margin = 12
    body_h = 900  # BEV displayed height
    # scale vertical BEV to body_h
    scale = body_h / bev_vertical_img.height
    bev_w = int(round(bev_vertical_img.width * scale))
    bev_h = body_h
    bev_scaled = bev_vertical_img.resize((bev_w, bev_h), Image.Resampling.LANCZOS)
    # surround collage keeps 1440x540, vertically centered in body
    surr_w, surr_h = surround_img.size
    body_w = surr_w + gap + bev_w
    canvas_w = margin * 2 + body_w
    canvas_h = header_h + body_h + margin * 2
    canvas = Image.new('RGB', (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 7),
              f'{SCENE}  local_idx={frame_idx:02d}  |  Left: 6V surround-view  |  Right: BEV vertical (forward +x ↑, left +y ←)',
              font=font_title, fill=(0, 0, 0))
    # left surround, vertically centered
    sy = header_h + margin + (body_h - surr_h) // 2
    canvas.paste(surround_img, (margin, sy))
    # right BEV
    bx = margin + surr_w + gap
    by = header_h + margin
    canvas.paste(bev_scaled, (bx, by))
    draw.rectangle([bx, by, bx + 140, by + 26], fill=(255, 255, 255))
    draw.text((bx + 4, by + 4), 'BEV prediction', font=font_small, fill=(0, 0, 0))
    return canvas

bev_vertical_imgs = []
comb_imgs = []
for i, (pf, inf) in enumerate(zip(pred_frames, info_frames)):
    curr_vectors, id_info = make_id_info_and_vectors(pf)
    bev_img = render_vertical_bev(curr_vectors, id_info, BEV_DIR / f'{i:03d}.png')
    bev_vertical_imgs.append(bev_img)
    surround_img = Image.open(SURR_DIR / f'{i:03d}.png').convert('RGB')
    comb = make_side_by_side(i, surround_img, bev_img)
    comb.save(COMB_DIR / f'{i:03d}.png')
    comb_imgs.append(comb)

# GIFs
bev_vertical_imgs[0].save(SUP / 'bev_vertical_pred.gif', save_all=True,
                         append_images=bev_vertical_imgs[1:], duration=100, loop=0)
comb_imgs[0].save(SUP / 'bev_with_surround_views.gif', save_all=True,
                  append_images=comb_imgs[1:], duration=100, loop=0)

# key stills
for idx in [0, min(20, len(comb_imgs)-1), len(comb_imgs)-1]:
    comb_imgs[idx].save(SUP / f'bev_with_surround_views_{idx:03d}.png')
    bev_vertical_imgs[idx].save(SUP / f'bev_vertical_{idx:03d}.png')

# contact sheet: 5 key frames (2x3 grid)
key_idxs = [0, 10, 20, 30, min(40, len(comb_imgs)-1)]
cell_w, cell_h = 900, 520
sheet = Image.new('RGB', (cell_w * 2, cell_h * 3), (255, 255, 255))
draw = ImageDraw.Draw(sheet)
for k, idx in enumerate(key_idxs):
    im = comb_imgs[idx].copy()
    im.thumbnail((cell_w - 16, cell_h - 38), Image.Resampling.LANCZOS)
    x = (k % 2) * cell_w + (cell_w - im.width) // 2
    y = (k // 2) * cell_h + 30 + (cell_h - 38 - im.height) // 2
    sheet.paste(im, (x, y))
    draw.text(((k % 2) * cell_w + 10, (k // 2) * cell_h + 5), f'frame {idx:02d}', font=font_label, fill=(0, 0, 0))
sheet.save(SUP / 'surround_bev_contact_sheet.png')

# Validation
def colored_pixel_count(im):
    a = np.array(im.convert('RGB'))
    r = ((a[...,0] > 150) & (a[...,1] < 130) & (a[...,2] < 130)).sum()
    g = ((a[...,1] > 100) & (a[...,0] < 120) & (a[...,2] < 120)).sum()
    b = ((a[...,2] > 150) & (a[...,0] < 150) & (a[...,1] < 180)).sum()
    return int(r + g + b)

report = {'scene': SCENE, 'checks': {}, 'stats': {}}
def add(name, ok, detail):
    report['checks'][name] = {'pass': bool(ok), 'detail': detail}
    print(('PASS' if ok else 'FAIL'), name, '-', detail)

add('prediction_matches_scene_tokens', [f['meta']['token'] for f in pred_frames] == [f['token'] for f in info_frames],
    f'pred_frames={len(pred_frames)}, info_frames={len(info_frames)}')
bev_pngs = sorted(BEV_DIR.glob('*.png'))
add('bev_vertical_png_count', len(bev_pngs) == len(pred_frames), f'pngs={len(bev_pngs)}, expected={len(pred_frames)}')
bev_sizes = sorted(set(Image.open(p).size for p in bev_pngs))
add('bev_vertical_size', len(bev_sizes) == 1 and bev_sizes[0][1] > bev_sizes[0][0],
    f'BEV vertical sizes={bev_sizes} (height > width means portrait/up-down orientation)')
comb_pngs = sorted(COMB_DIR.glob('*.png'))
add('combined_png_count', len(comb_pngs) == len(pred_frames), f'pngs={len(comb_pngs)}, expected={len(pred_frames)}')
comb_sizes = sorted(set(Image.open(p).size for p in comb_pngs))
add('combined_consistent_size', len(comb_sizes) == 1, f'combined sizes={comb_sizes}')
add('combined_is_wider_than_tall_for_left_right_layout', comb_sizes[0][0] > comb_sizes[0][1],
    f'combined_w={comb_sizes[0][0]}, combined_h={comb_sizes[0][1]}')
# Check that BEV sits to the right of camera collage by comparing tile positions in frame 0
a = np.array(comb_imgs[0])
# left side color pixels are camera imagery, right side contains BEV colored line pixels
w = a.shape[1]
right_colored = colored_pixel_count(Image.fromarray(a[:, int(w*0.72):]))
add('bev_colored_lines_on_right_side', right_colored > 500, f'right-side colored pixels={right_colored}')
for gname in ['bev_with_surround_views.gif', 'bev_vertical_pred.gif']:
    gp = SUP / gname
    ok = gp.exists() and gp.stat().st_size > 0
    n = Image.open(gp).n_frames if ok else 0
    add(f'{gname}_frames', ok and n == len(pred_frames), f'size={gp.stat().st_size if ok else 0}, frames={n}')
add('surround_views_png_count', len(list(SURR_DIR.glob('*.png'))) == len(pred_frames),
    f'pngs={len(list(SURR_DIR.glob("*.png")))}, expected={len(pred_frames)}')
bev_col = [colored_pixel_count(im) for im in bev_vertical_imgs]
add('all_bev_frames_have_colored_lines', min(bev_col) > 500,
    f'BEV colored pixels min/mean/max={min(bev_col)}/{np.mean(bev_col):.0f}/{max(bev_col)}')

report['stats'].update({
    'frames': len(pred_frames),
    'cameras_per_frame': 6,
    'bez_vertical_size': [bev_sizes[0][1] if bev_sizes else None, bev_sizes[0][0] if bev_sizes else None],
    'combined_size': [comb_sizes[0][0], comb_sizes[0][1]] if comb_sizes else None,
    'layout': 'surround collage on left, vertical BEV on right',
    'bev_orientation': 'forward +x is up, left +y is left (90 deg CCW from original)',
})
report['overall_pass'] = all(v['pass'] for v in report['checks'].values())
with open(SUP / 'surround_validation_report.json', 'w') as f:
    json.dump(report, f, indent=2)
print('\nOVERALL:', 'PASS' if report['overall_pass'] else 'FAIL')
