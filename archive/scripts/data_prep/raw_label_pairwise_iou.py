import pandas as pd, numpy as np
from itertools import permutations

df = pd.read_csv('train.csv')                       # ham, rad_id sütunlu CSV
df = df[df['class_name'] != 'No finding'].dropna(subset=['x_min']).copy()

def iou_vec(a, b):
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[:,2]-b[:,0])*(b[:,3]-b[:,1]) - inter + 1e-9)

rows = []
for img, g in df.groupby('image_id'):
    readers = g['rad_id'].unique()
    for A, B in permutations(readers, 2):                 # her sıralı okuyucu çifti
        ga, gb = g[g.rad_id == A], g[g.rad_id == B]
        for _, a in ga.iterrows():
            same = gb[gb.class_id == a.class_id]
            if len(same):
                best = iou_vec(a[['x_min','y_min','x_max','y_max']].values.astype(float),
                               same[['x_min','y_min','x_max','y_max']].values.astype(float)).max()
            else:
                best = 0.0                                # diğer okuyucu bu sınıfta kutu çizmemiş
            rows.append(dict(class_name=a.class_name, best_iou=best))

r = pd.DataFrame(rows)
r['matched'] = r.best_iou >= 0.35
print("Kutu sayısı (okuyucu çiftleri üzerinden):", len(r))
print("Ortalama en iyi eşleşme IoU (eşleşme yoksa 0):", round(r.best_iou.mean(), 3))
print("Ortalama IoU, sadece eşleşenler (IoU >= 0.35):", round(r[r.matched].best_iou.mean(), 3))
print("Eşleşen kutu oranı:", round(r.matched.mean(), 3))
print(r.groupby('class_name').agg(mean_best_iou=('best_iou', 'mean'), matched_rate=('matched', 'mean'),
                                  mean_iou_matched=('best_iou', lambda s: s[s >= 0.35].mean())).round(3))