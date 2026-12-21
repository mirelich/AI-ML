"""Forest Fires. Сравнение сложности моделей при фиксированном тесте."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
FEATURES = ['temp', 'RH', 'wind', 'rain']
SEED = 3


def load():
    data = pd.read_csv(ROOT / 'forestfires.csv')
    assert data.shape == (517, 13) and not data.isna().any().any()
    assert data.area.ge(0).all()
    x = data[FEATURES].to_numpy()
    z = np.log1p(data.area.to_numpy())
    groups = data.groupby(FEATURES).ngroup().to_numpy()
    return x, z, groups


def split(x, groups):
    splitter = GroupShuffleSplit(1, test_size=.2, random_state=SEED)
    dev, test = next(splitter.split(x, groups=groups))
    assert not set(groups[dev]) & set(groups[test])
    return dev, test


def models():
    yield 'Mean', 0, DummyRegressor(strategy='mean')
    for d in range(1, 6):
        yield 'Poly', d, make_pipeline(
            StandardScaler(), PolynomialFeatures(d, include_bias=False),
            LinearRegression(tol=1e-10))
    for alpha in np.logspace(-3, 5, 9):
        yield 'Ridge', alpha, make_pipeline(
            StandardScaler(), PolynomialFeatures(4, include_bias=False),
            StandardScaler(), Ridge(alpha=alpha, solver='svd'))
    for depth in [1, 2, 3, 5, 8, 12, 20, None]:
        yield 'Tree', depth or 0, DecisionTreeRegressor(
            max_depth=depth, random_state=SEED)


def validate(x, z, groups, dev):
    rows = []
    for repeat in range(5):
        cv = GroupKFold(5, shuffle=True, random_state=SEED + repeat)
        for fold, (a, b) in enumerate(cv.split(x[dev], groups=groups[dev])):
            tr, va = dev[a], dev[b]
            assert not set(groups[tr]) & set(groups[va])
            for name, param, model in models():
                model.fit(x[tr], z[tr])
                errors = [root_mean_squared_error(z[i], model.predict(x[i]))
                          for i in [tr, va]]
                rows.append([name, param, repeat, fold, *errors])
    scores = pd.DataFrame(rows, columns=[
        'model', 'param', 'repeat', 'fold', 'train', 'valid'])
    stats = scores.groupby(['model', 'param'], sort=False).agg(
        train=('train', 'mean'), valid=('valid', 'mean'),
        sd=('valid', 'std'), median=('valid', 'median'),
        worst=('valid', 'max')).reset_index()
    stats['gap'] = stats.valid - stats.train
    return scores, stats


def evaluate(x, z, dev, test, stats):
    # Контрольные сложные модели фиксированы до обращения к тесту.
    selected = stats.loc[stats.groupby('model').valid.idxmin()]
    keys = set(zip(selected.model, selected.param))
    pred = pd.DataFrame(x[test], columns=FEATURES)
    pred['row'] = test + 1
    pred['area'] = np.expm1(z[test])
    results = []
    for name, param, model in models():
        key = name, param
        if key not in keys | {('Poly', 4), ('Tree', 0)}:
            continue
        model.fit(x[dev], z[dev])
        y = model.predict(x[test])
        label = f'{name}_{param:g}'
        pred[label] = y
        # В гектарах показываем только численно представимые оценки.
        with np.errstate(over='ignore'):
            area = np.maximum(0, np.expm1(y))
        mae = (mean_absolute_error(pred.area, area)
               if np.isfinite(area).all() else np.nan)
        results.append([label, key in keys,
                        root_mean_squared_error(z[dev], model.predict(x[dev])),
                        root_mean_squared_error(z[test], y),
                        r2_score(z[test], y), mae])
    return pred, pd.DataFrame(results, columns=[
        'model', 'selected', 'train', 'test', 'r2', 'mae_ha'])


def main():
    x, z, groups = load()
    dev, test = split(x, groups)
    scores, stats = validate(x, z, groups, dev)
    pred, results = evaluate(x, z, dev, test, stats)
    for name, frame in [('folds', scores), ('validation', stats),
                        ('predictions', pred), ('test', results)]:
        frame.to_csv(ROOT / (name + '.csv'), index=False)
    print('Подбор и тест', len(dev), len(test))
    print(stats.to_string(index=False))
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
