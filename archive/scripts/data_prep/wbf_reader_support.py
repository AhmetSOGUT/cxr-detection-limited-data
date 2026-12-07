import pandas as pd, numpy as np
from ensemble_boxes import weighted_boxes_fusion

IOU_THR = 0.35
df = pd.read_csv('train.csv')                      # ham, rad_id sütunlu CSV
df = df[df['class_name'] != 'No finding'].copy()
names = df.drop_duplicates('class_id').set_index('class_id')['class_name']

def iou(a, b):
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[:,2]-b[:,0])*(b[:,3]-b[:,1]) - inter + 1e-9)

rows = []
for img_id, g in df.groupby('image_id'):
    boxes  = g[['x_min', 'y_min', 'x_max', 'y_max']].values.astype(float)
    labels = g['class_id'].values.astype(int)
    rads   = g['rad_id'].values
    fb, fs, fl = weighted_boxes_fusion([(boxes / 10000.0).tolist()], [[1.0] * len(labels)],
                                       [labels.tolist()], weights=None,
                                       iou_thr=IOU_THR, skip_box_thr=0.0001)
    for b, l in zip(fb * 10000.0, fl.astype(int)):
        m = labels == l
        support = len(set(rads[m][iou(b, boxes[m]) >= IOU_THR]))
        rows.append(dict(image_id=img_id, class_id=l, support=support))

res = pd.DataFrame(rows)
res['class_name'] = res.class_id.map(names)
print("Birleştirilmiş kutu sayısı:", len(res))
print(res.support.value_counts(normalize=True).sort_index().round(3))
print(pd.crosstab(res.class_name, res.support, normalize='index').round(2))