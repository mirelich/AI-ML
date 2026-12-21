from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error

root = Path(__file__).resolve().parent
def read_table(name):
    return pd.read_csv(root / name, sep='\t', header=None)


source = read_table('ticdata2000.txt')
external = read_table('ticeval2000.txt')
target = read_table('tictgts2000.txt')[0]
X = pd.concat([source.iloc[:, :-1], external], ignore_index=True)
y = pd.concat([source[85], target], ignore_index=True)
assert X.shape == (9822, 85) and set(y) == {0, 1}
# Разбиение вручную, отдельный контрольный набор UCI не перемешиваем.
ids = np.random.default_rng(3).permutation(len(source))
cut = int(.8 * len(ids))
train, val = ids[:cut], ids[cut:]
test = np.arange(len(source), len(X))
print(X.shape, [len(i) for i in (train, val, test)], y.iloc[test].mean())


def fit(kind, value):
    steps = [StandardScaler()]
    if kind == 'poly':
        steps += [SelectKBest(f_regression, k=4),
                  PolynomialFeatures(value, include_bias=False), StandardScaler()]
    steps.append(Ridge(alpha=value) if kind == 'ridge' else LinearRegression(tol=1e-10))
    model = make_pipeline(*steps).fit(X.iloc[train], y.iloc[train])
    scores = [model.score(X.iloc[i], y.iloc[i]) for i in (train, val, test)]
    mae = mean_absolute_error(y.iloc[test], model.predict(X.iloc[test]))
    return [kind, value, *scores, mae]


rows = [fit('linear', 0)]
rows += [fit('poly', d) for d in range(1, 5)]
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
        ax.set_yscale('symlog', linthresh=.1)
        ax.set_xticks(range(1, 5))
    ax.set(xlabel=label, ylabel='R²')
    ax.grid(alpha=.25)
    ax.legend()
fig.savefig(root / 'scores.png', dpi=180)
