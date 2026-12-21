"""Графики для пояснительной записки."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiment import ROOT

data = pd.read_csv(ROOT / 'forestfires.csv')
v = pd.read_csv(ROOT / 'validation.csv')
pred = pd.read_csv(ROOT / 'predictions.csv')
rain = pd.read_csv(ROOT / 'rain_check.csv')
blue, red, green = '#235679', '#bd5426', '#14806a'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.axisbelow': True})


def save(name):
    for ax in plt.gcf().axes:
        ax.grid(axis='y', alpha=.2)
    plt.savefig(ROOT / (name + '.png'), dpi=180, bbox_inches='tight')
    plt.close()


fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
for ax, values, desc in zip(axes, [data.area, np.log1p(data.area)],
                            ['Площадь, га', 'ln(1 + площадь)']):
    ax.hist(values, bins=25, color=blue, edgecolor='white')
    ax.set(xlabel=desc, ylabel='Число наблюдений')
save('distribution')

for name, xlabel in [('Poly', 'Степень полинома'),
                     ('Tree', 'Максимальная глубина'),
                     ('Ridge', 'Коэффициент α')]:
    group = v[v.model == name]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
    x = np.arange(len(group))
    ticks = [('∞' if a == 0 else f'{a:g}') for a in group.param]
    for key, label, colour in [('train', 'Обучение', blue),
                                ('valid', 'Проверка', red),
                                ('median', 'Медиана проверки', green)]:
        ax.plot(x, group[key], 'o-', color=colour, label=label)
    if name != 'Tree':
        ax.set_yscale('log')
    ax.set(xticks=x, xticklabels=ticks, xlabel=xlabel, ylabel='RMSE по ln(1 + area)')
    ax.legend(fontsize=10)
    save(name.lower())

fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
for key, label, c in [('with_rain','С осадками',red),
                      ('without_rain','Без осадков',blue)]:
    ax.semilogy(range(1, 6), rain.groupby('degree')[key].mean(),
                'o-', label=label, color=c)
ax.set(xlabel='Степень полинома', ylabel='Средняя RMSE', xticks=range(1, 6))
ax.legend()
save('rain')

fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained', sharey=True)
for ax, column, title in zip(axes, ['Tree_1','Tree_0'],
                            ['Глубина 1', 'Без ограничения']):
    ax.plot([0, 6], [0, 6], '--', lw=1, color=green)
    ax.scatter(np.log1p(pred.area), pred[column], color=blue, alpha=.5, s=22)
    ax.set(title=title, xlabel='Факт, ln(1 + area)', xlim=(-.2, 6), ylim=(-.2, 6))
axes[0].set_ylabel('Прогноз, ln(1 + area)')
save('forecast')
