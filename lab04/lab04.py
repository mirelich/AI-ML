from pathlib import Path
from itertools import product
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import numpy as np
from zipfile import ZipFile
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

root = Path(__file__).resolve().parent
def load_letters(filename):
    # Растеризуем отрезки каждого символа на сетке 12 × 12.
    rows = []
    with ZipFile(root / filename) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            lines = [line.split() for line in archive.read(entry).splitlines() if line]
            label = 'ACDEFGHLPR'[int(lines[0][0]) - 1]
            xy = np.array([line[3:7] for line in lines], float).reshape(-1, 2)
            xy -= xy.min(axis=0)
            xy *= 11 / np.maximum(xy.max(axis=0), 1)
            grid = np.zeros((12, 12))
            for a, b in xy.reshape(-1, 2, 2):
                x, y = np.rint(np.linspace(a, b, 48)).astype(int).T
                grid[y, x] = 1
            rows.append([*grid.ravel(), label])
    return pd.DataFrame(rows, columns=[*range(144), 'classe'])


pool = load_letters('learn.zip')
test = load_letters('test.zip')
train, val = train_test_split(pool, test_size=.2, stratify=pool.classe,
                              random_state=3)
assert len(pool) == 1000 and len(test) == 5000
sets = [train, val, test]
print([len(s) for s in sets])
scaler = StandardScaler()
features = pool.columns[:-1]
scaler.fit(train[features])
X, V, T = [scaler.transform(s[features]) for s in sets]
rows, winners = [], []
for name, solvers, rates in [('Perceptron', ['sgd'], [.001, .01, .1]),
                             ('MLP', ['adam', 'sgd'], [.001, .01])]:
    best, winner = -1, None
    for solver, eta, alpha in product(solvers, rates, [.0001, .01]):
        if name == 'Perceptron':
            model = Perceptron(eta0=eta, alpha=alpha, penalty='l2', random_state=3)
        else:
            model = MLPClassifier((64, 32), solver=solver, learning_rate_init=eta,
                                  alpha=alpha, max_iter=250, random_state=3,
                                  tol=.0005, n_iter_no_change=6)
        model.fit(X, train.classe)
        score = model.score(V, val.classe)
        rows.append(dict(model=name, solver=solver, eta=eta, alpha=alpha,
                         train=model.score(X, train.classe), val=score))
        if score > best:
            best, winner = score, model
    pred = winner.predict(T)
    winners.append(dict(model=name, val=best, test=(pred == test.classe).mean()))
    cm = confusion_matrix(test.classe, pred)
    pd.DataFrame(cm, index=winner.classes_, columns=winner.classes_).to_csv(
        root / f'{name}_matrix.csv')
df = pd.DataFrame(rows)
df.to_csv(root / 'grid.csv', index=False)
print(df, winners)
pd.DataFrame(winners).to_csv(root / 'test.csv', index=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for ax, (name, part) in zip(axes, df.groupby('model', sort=False)):
    for (solver, alpha), g in part.groupby(['solver', 'alpha']):
        ax.semilogx(g.eta, g.val, 'o-', label=f'{solver}, α={alpha}')
    ax.set(title=name, xlabel='Шаг обучения', ylabel='Точность на валидации')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
fig.savefig(root / 'grid.png', dpi=180)
