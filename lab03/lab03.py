from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error

root = Path(__file__).resolve().parent
names = [line.split()[1] for line in (root / 'communities.names').read_text(
    encoding='latin1').splitlines() if line.lower().startswith('@attribute')]
data = pd.read_csv(root / 'communities.data', names=names, na_values='?')
X, y = data.iloc[:, 5:-1], data.iloc[:, -1]
# Случайное разбиение вручную. Валидация служит для выбора параметров.
ids = np.random.default_rng(8).permutation(len(data))
a, b = int(.6 * len(ids)), int(.8 * len(ids))
train, val, test = ids[:a], ids[a:b], ids[b:]
print(X.shape, [len(i) for i in (train, val, test)])


def fit(kind, value):
    steps = [SimpleImputer(strategy='median'), StandardScaler()]
    if kind == 'poly':
        steps += [SelectKBest(f_regression, k=6),
                  PolynomialFeatures(value, include_bias=False), StandardScaler()]
    steps.append(Ridge(alpha=value) if kind == 'ridge' else LinearRegression())
    model = make_pipeline(*steps).fit(X.iloc[train], y.iloc[train])
    scores = [model.score(X.iloc[i], y.iloc[i]) for i in (train, val, test)]
    mae = mean_absolute_error(y.iloc[test], model.predict(X.iloc[test]))
    return [kind, value, *scores, mae]


rows = [fit('linear', 0)]
rows += [fit('poly', d) for d in range(1, 6)]
rows += [fit('ridge', v) for v in np.logspace(-2, 4, 7)]
df = pd.DataFrame(rows, columns=['model', 'value', 'train', 'val', 'test', 'MAE'])
df.to_csv(root / 'scores.csv', index=False)
print(df, df.loc[df.val.idxmax()])
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for ax, kind, label in zip(axes, ['poly', 'ridge'], ['Степень полинома', 'Коэффициент α']):
    part = df[df.model == kind]
    for key, name in zip(['train', 'val', 'test'], ['Обучение', 'Валидация', 'Тест']):
        ax.plot(part.value, part[key], 'o-', label=name)
    if kind == 'ridge':
        ax.set_xscale('log')
    else:
        ax.set_xticks(range(1, 6))
    ax.set(xlabel=label, ylabel='R²')
    ax.grid(alpha=.25)
    ax.legend()
fig.savefig(root / 'scores.png', dpi=180)
