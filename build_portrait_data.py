import os, json, math
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance, ImageOps
import numpy as np

IMG_PATH = r'd:\Penguin Live\Pengu.jpeg'
SCRATCH_DIR = r'd:\Penguin Live'
OUT_JS = r'd:\Penguin Live\portrait-data.js'

COLS = 250
ROWS = 104
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7

# Exact polygon helper
def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside

def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d

# Polygons traced carefully from coord_grid.png & face_grid.png (1024x576)
# The photo is fit inside the original landscape canvas to preserve its full frame.
source_image = Image.open(IMG_PATH).convert('RGB')
source_image.thumbnail((W, H), Image.Resampling.LANCZOS)
framed_image = Image.new('RGB', (W, H), (0, 0, 0))
photo_left = (W - source_image.width) // 2
photo_top = (H - source_image.height) // 2
framed_image.paste(source_image, (photo_left, photo_top))
photo_width, photo_height = source_image.size

EYE_L = {'cx': photo_left + photo_width * 0.39, 'cy': photo_top + photo_height * 0.34, 'rx': photo_width * 0.042, 'ry': photo_height * 0.020, 'tilt': -0.06, 'iris_x': photo_left + photo_width * 0.39, 'iris_y': photo_top + photo_height * 0.34}
EYE_R = {'cx': photo_left + photo_width * 0.56, 'cy': photo_top + photo_height * 0.37, 'rx': photo_width * 0.038, 'ry': photo_height * 0.020, 'tilt': -0.10, 'iris_x': photo_left + photo_width * 0.56, 'iris_y': photo_top + photo_height * 0.37}

FACE_POLY = [
    (0.24, 0.22), (0.43, 0.19), (0.63, 0.25), (0.72, 0.39),
    (0.68, 0.56), (0.57, 0.67), (0.38, 0.66), (0.25, 0.55), (0.21, 0.39)
]
HAND_POLY = [
    (0.65, 0.40), (0.79, 0.42), (0.92, 0.51), (1.0, 0.58),
    (1.0, 0.91), (0.86, 1.0), (0.73, 0.87), (0.67, 0.69), (0.62, 0.52)
]
BODY_POLY = [
    (0.14, 0.68), (0.30, 0.62), (0.56, 0.65), (0.73, 0.82),
    (0.79, 1.0), (0.08, 1.0), (0.08, 0.80)
]
HAIR_POLYS = [
    [(0.10, 0.02), (0.57, 0.00), (0.78, 0.16), (0.72, 0.31),
     (0.58, 0.25), (0.45, 0.19), (0.32, 0.23), (0.17, 0.37),
     (0.02, 0.31), (0.04, 0.16)],
    [(0.00, 0.17), (0.28, 0.20), (0.33, 0.47), (0.23, 0.66),
     (0.38, 0.83), (0.25, 1.00), (0.00, 0.88), (0.00, 0.52)],
    [(0.62, 0.20), (0.82, 0.22), (0.87, 0.43), (0.79, 0.70),
     (0.74, 0.97), (0.58, 0.85), (0.66, 0.61), (0.72, 0.43)]
]

def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    # Almond shape boundary: |v| <= (1 - u^2)^0.72
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        # Normalize v to [-1, 1] inside almond vertical span
        return (u, v / (max_v + 1e-6), max_v)
    return None

img = framed_image.convert('L')
photo_gray = img.crop((photo_left, photo_top, photo_left + photo_width, photo_top + photo_height))
photo_gray = ImageOps.autocontrast(photo_gray, cutoff=1)
photo_gray = ImageEnhance.Contrast(photo_gray).enhance(1.16)
photo_gray = photo_gray.filter(ImageFilter.UnsharpMask(radius=1.1, percent=125, threshold=3))
img = Image.new('L', (W, H), 0)
img.paste(photo_gray, (photo_left, photo_top))
smooth = img.filter(ImageFilter.GaussianBlur(radius=1.1))
raw_arr = np.array(img, dtype=float)
sm_arr = np.array(smooth, dtype=float)

# Rich ASCII density ramp matching reference aesthetic
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = framed_image.copy()
mdraw = ImageDraw.Draw(mask_img)

# Preview render
prev = Image.new('RGB', (1280, 720), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
try:
    font = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', int(720 / ROWS * 1.08))
except Exception:
    font = ImageFont.load_default()
sx_p, sy_p = 1280 / COLS, 720 / ROWS

# Compute eyelid baseline luminance from forehead/brow skin right above each eye
def sample_val(x, y):
    c = min(COLS - 1, max(0, int(x / CW)))
    r = min(ROWS - 1, max(0, int(y / CH)))
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
    return 0.52 * sm_arr[y0:y1, x0:x1].mean() + 0.48 * raw_arr[y0:y1, x0:x1].mean()

region_counts = {1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0}

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        raw_v = 0.50 * val_sm + 0.35 * val_raw + 0.15 * val_p90

        inside_photo = photo_left <= cx < photo_left + photo_width and photo_top <= cy < photo_top + photo_height
        u = (cx - photo_left) / photo_width if inside_photo else -1
        v_photo = (cy - photo_top) / photo_height if inside_photo else -1
        region = R_BODY
        extra = {}
        eye_l = eye_local_coords(cx, cy, EYE_L)
        eye_r = eye_local_coords(cx, cy, EYE_R)
        if inside_photo and eye_l is not None:
            region = R_EYE_L
            extra = {'u': round(eye_l[0], 3), 'v': round(eye_l[1], 3)}
        elif inside_photo and eye_r is not None:
            region = R_EYE_R
            extra = {'u': round(eye_r[0], 3), 'v': round(eye_r[1], 3)}
        elif inside_photo and point_in_poly(u, v_photo, FACE_POLY):
            region = R_FACE
        elif inside_photo and point_in_poly(u, v_photo, HAND_POLY):
            region = R_HAND
        elif inside_photo and point_in_poly(u, v_photo, BODY_POLY):
            region = R_BODY
        elif inside_photo and any(point_in_poly(u, v_photo, poly) for poly in HAIR_POLYS):
            region = R_HAIR

        # Region-specific tone shaping
        v = min(255.0, max(0.0, (raw_v - 6.0) * 1.32))
        threshold = 12.0

        if v < threshold:
            continue

        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            hw = min(1.0, 0.28 + max(0.0, v_photo - 0.12) * 0.95)
            hz = 1 if u < 0.43 else 2
            hs = int((u * 20 + v_photo * 8) % 16)

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))

        # Pack compactly: [c, r, idx, lum, region, hw_int(0..100), hs, hz, u_or_edge, v_or_0]
        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
        region_counts[region] += 1

        # Draw preview
        if idx > 0:
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

        # Draw mask overlay color
        colors = {
            R_HAIR: (40, 140, 255) if hz in (0, 1, 2) else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BINDI: (255, 40, 80),
            R_HAND: (230, 110, 255),
            R_BODY: (170, 170, 170),
        }
        col_rgb = colors[region]
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=col_rgb)

# Save diagnostic images
prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

# Write portrait-data.js
payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [(photo_left + photo_width * 0.48) / W, (photo_top + photo_height * 0.46) / H],
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

with open(OUT_JS, 'w') as f:
    f.write(f'// Auto-generated from full-frame ASCII source ({COLS}x{ROWS} grid)\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
