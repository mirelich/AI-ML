from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

root = Path(__file__).resolve().parent


def describe(s):
    letters = sum(c.isalpha() for c in s)
    return dict(length=len(s), words=len(s.split()),
                digits=sum(c.isdigit() for c in s),
                capitals=sum(c.isupper() for c in s) / max(1, letters),
                exclamations=s.count('!'), money=len(re.findall(r'[£$€]', s)),
                links=len(re.findall(r'www\.|https?://|\.com', s.lower())),
                numbers=len(re.findall(r'\d{5,}', s)))


raw = root / 'SMSSpamCollection'
if raw.exists():
    pairs = [line.split('\t', 1) for line in raw.read_text(encoding='utf8').split('\n')
             if line.strip()]
    frame = pd.DataFrame([describe(s) for _, s in pairs])
    frame['label'] = [label for label, _ in pairs]
    frame.to_csv(root / 'features.csv', index=False)
frame = pd.read_csv(root / 'features.csv')
labels = frame.pop('label')
print(labels.value_counts())
X = StandardScaler().fit_transform(np.log1p(frame))
models = {
    'KMeans 1': KMeans(2, n_init=1, random_state=8),
    'KMeans 20': KMeans(2, n_init=20, random_state=8),
    'Ward': AgglomerativeClustering(2, linkage='ward'),
    'Average': AgglomerativeClustering(2, linkage='average'),
    'GMM full': GaussianMixture(2, covariance_type='full', random_state=8),
    'GMM diag': GaussianMixture(2, covariance_type='diag', random_state=8)
}
rows, predictions = [], {}
for name, model in models.items():
    pred = model.fit_predict(X)
    predictions[name] = pred
    rows.append([name, adjusted_rand_score(labels, pred),
                 normalized_mutual_info_score(labels, pred), int(pred.sum())])
scores = pd.DataFrame(rows, columns=['model', 'ARI', 'NMI', 'size1'])
scores.to_csv(root / 'scores.csv', index=False)
best = scores.loc[scores.ARI.idxmax(), 'model']
table = pd.crosstab(labels, predictions[best])
table.to_csv(root / 'clusters.csv')
print(scores, best, table)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
scores.set_index('model')[['ARI', 'NMI']].plot.barh(ax=axes[0])
axes[0].set(xlabel='Согласие с разметкой', ylabel='')
table.T.plot.bar(ax=axes[1], rot=0, color=['#277695', '#de8937'])
axes[1].set(xlabel='Номер кластера', ylabel='Число сообщений', title=best)
fig.savefig(root / 'clusters.png', dpi=180)
