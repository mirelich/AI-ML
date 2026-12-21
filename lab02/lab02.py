from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
axis = np.linspace(-0.625, 0.625, 81)
x1, x2 = np.meshgrid(axis, axis)
# |x1 + x2| <= 1.25 < pi/2. Разрывов тангенса нет.
y = np.tan(x1 + x2) * np.sin(x1)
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
for ax, var, fixed, c in zip(axes, ['x1', 'x2'], ['x2', 'x1'], [0, .375]):
    part = data[data[fixed] == c]
    ax.scatter(part[var], part.y, s=12)
    ax.set(title=f'{fixed} = {c}', xlabel=var, ylabel='y')
    ax.grid(alpha=.25)
fig.savefig(root / 'slices.png', dpi=180)
fig = plt.figure(figsize=(7, 5), layout='constrained')
ax = fig.add_subplot(projection='3d')
ax.plot_surface(x1, x2, data.y.to_numpy().reshape(x1.shape), cmap='viridis')
ax.set(xlabel='x1', ylabel='x2', zlabel='y')
fig.savefig(root / 'surface.png', dpi=180)
if '--no-show' not in sys.argv:
    plt.show()
