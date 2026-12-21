from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

root = Path(__file__).resolve().parent
data = np.loadtxt(root / 'synthetic_control.data')
assert data.shape == (600, 60)
# Разметка из описания UCI нужна только для оценки разбиений.
names = ['Норма', 'Цикл', 'Рост', 'Спад', 'Сдвиг вверх', 'Сдвиг вниз']
labels = np.repeat(names, 100)
time = np.arange(60) - 29.5
slope = data @ time / (time @ time)
centered = data - data.mean(axis=1, keepdims=True)
residual = centered - slope[:, None] * time
power = np.abs(np.fft.rfft(centered, axis=1))[:, 1:] ** 2
# Находим наибольший скачок между соседними окнами по 8 точек.
windows = np.lib.stride_tricks.sliding_window_view(data, 8, axis=1).mean(axis=2)
diff = windows[:, 8:] - windows[:, :-8]
# Сравниваем линейный тренд с лучшей двухуровневой ступенью.
steps = []
for k in range(8, 53):
    left, right = data[:, :k], data[:, k:]
    steps.append((k * left.var(axis=1) + (60-k) * right.var(axis=1)) / 60)
gain = residual.var(axis=1) - np.min(steps, axis=0)
features = pd.DataFrame(dict(
    step_gain=gain, mean=data.mean(axis=1), std=data.std(axis=1), slope=slope,
    residual=residual.std(axis=1),
    peak=power.max(axis=1) / power.sum(axis=1),
    up=diff.max(axis=1), down=diff.min(axis=1),
    roughness=np.diff(data, axis=1).std(axis=1)))
features.to_csv(root / 'features.csv', index=False)
X = StandardScaler().fit_transform(features)
models = {
    'KMeans 1': KMeans(6, n_init=1, random_state=3),
    'KMeans 20': KMeans(6, n_init=20, random_state=3),
    'Ward': AgglomerativeClustering(6, linkage='ward'),
    'Average': AgglomerativeClustering(6, linkage='average'),
    'GMM full': GaussianMixture(6, covariance_type='full', random_state=3),
    'GMM diag': GaussianMixture(6, covariance_type='diag', random_state=3)
}
rows, predictions = [], {}
for name, model in models.items():
    pred = model.fit_predict(X)
    predictions[name] = pred
    rows.append([name, adjusted_rand_score(labels, pred),
                 normalized_mutual_info_score(labels, pred)])
scores = pd.DataFrame(rows, columns=['model', 'ARI', 'NMI'])
scores.to_csv(root / 'scores.csv', index=False)
best = scores.loc[scores.ARI.idxmax(), 'model']
table = pd.crosstab(labels, predictions[best]).loc[names]
table.to_csv(root / 'clusters.csv')
print(scores, best, table)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
scores.set_index('model').plot.barh(ax=axes[0])
axes[0].set(xlabel='Согласие с разметкой', ylabel='')
ax = axes[1]
ax.imshow(table, cmap='Blues', vmin=0, vmax=100)
ax.set(xticks=range(6), yticks=range(6), yticklabels=names,
       xlabel='Номер кластера', title=best)
for (i, j), n in np.ndenumerate(table.values):
    ax.text(j, i, str(n), ha='center', va='center',
            color='white' if n > 50 else 'black')
fig.savefig(root / 'clusters.png', dpi=180)
