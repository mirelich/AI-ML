from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
axis = np.linspace(-4, 4, 65)
x1, x2 = np.meshgrid(axis, axis)
# В формуле варианта 8 единственная переменная x принята за x1.
y = 3 / (2 + np.exp(-2 * x1))
data = pd.DataFrame(dict(x1=x1.ravel(), x2=x2.ravel(), y=y.ravel()))
data.to_csv(root / 'data.csv', index=False)
data = pd.read_csv(root / 'data.csv')
stats = data.agg(['mean', 'min', 'max'])
print(stats)
stats.to_csv(root / 'stats.csv')
keep = (data.x1 < data.x1.mean()) | (data.x2 < data.x2.mean())
data[keep].to_csv(root / 'filtered.csv', index=False)
print('Отобрано строк', keep.sum())
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
for ax, var, fixed in zip(axes, ['x1', 'x2'], ['x2', 'x1']):
    part = data[data[fixed] == 0]
    ax.scatter(part[var], part.y, s=12)
    ax.set(title=f'{fixed} = 0', xlabel=var, ylabel='y', ylim=(-.05, 1.6))
    ax.grid(alpha=.25)
fig.savefig(root / 'slices.png', dpi=180)
fig = plt.figure(figsize=(7, 5), layout='constrained')
ax = fig.add_subplot(projection='3d')
ax.plot_surface(x1, x2, data.y.to_numpy().reshape(x1.shape), cmap='viridis')
ax.set(xlabel='x1', ylabel='x2', zlabel='y')
fig.savefig(root / 'surface.png', dpi=180)
if '--no-show' not in sys.argv:
    plt.show()
