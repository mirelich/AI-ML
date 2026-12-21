"""Проверка влияния осадков на тех же контрольных группах."""
from experiment import ROOT, SEED, load, split, models
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error
import numpy as np
import pandas as pd

x, z, groups = load()
dev, test = split(x, groups)
rows = []
for r in range(5):
    cv = GroupKFold(5, shuffle=True, random_state=SEED + r)
    for k, (a, b) in enumerate(cv.split(x[dev], groups=groups[dev])):
        tr, va = dev[a], dev[b]
        for name, d, reg in models():
            if name != 'Poly':
                continue
            row = [r, k, d, x[tr, 3].max(), x[va, 3].max()]
            for v in [x, x[:, :3]]:
                reg.fit(v[tr], z[tr])
                y = reg.predict(v[va])
                j = np.argmax(abs(y - z[va]))
                row.extend([root_mean_squared_error(z[va], y), va[j] + 1])
            rows.append(row)
df = pd.DataFrame(rows, columns=['repeat', 'fold', 'degree', 'train_rain',
    'valid_rain', 'with_rain', 'worst_row', 'without_rain', 'worst_no_rain'])
df.to_csv(ROOT / 'rain_check.csv', index=False)
print(df.groupby('degree')[['with_rain', 'without_rain']].agg(['mean','median']))
print(df.loc[df.with_rain.idxmax()])
print('Среднее по частям, га', *(np.expm1(z[t]).mean() for t in (dev, test)))
print('Максимум по частям, га', *(np.expm1(z[t]).max() for t in (dev, test)))
print('Число дождливых', *((x[t, 3] > 0).sum() for t in (dev, test)))
