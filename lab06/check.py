from common import ROOT, LABELS, normalize, keras, np
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, classification_report
import argparse
import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument('--test', action='store_true')
group.add_argument('--image', help='Светлая одежда на чёрном фоне')
parser.add_argument('--invert', action='store_true')
args = parser.parse_args()
model = keras.models.load_model(ROOT / 'fashion.keras', compile=False)
if args.test:
    _, (x, y) = keras.datasets.fashion_mnist.load_data()
    pred = model.predict(normalize(x), verbose=0).argmax(axis=1)
    report = classification_report(y, pred, target_names=LABELS, output_dict=True)
    pd.DataFrame(report).T.to_csv(ROOT / 'metrics.csv')
    print('Точность', report['accuracy'])
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    ax.imshow(cm, cmap='Blues')
    ax.set(xticks=range(10), yticks=range(10), yticklabels=LABELS,
           xlabel='Прогноз', ylabel='Истинный класс')
    ax.set_xticklabels(LABELS, rotation=40, ha='right')
    for (i, j), n in np.ndenumerate(cm):
        ax.text(j, i, str(n), ha='center', va='center',
                color='white' if n > 500 else 'black')
    fig.savefig(ROOT / 'matrix.png', dpi=160)
    Image.fromarray(x[0]).save(ROOT / 'sample.png')
else:
    im = ImageOps.pad(Image.open(args.image).convert('L'), (28, 28),
                      color=255 if args.invert else 0)
    if args.invert:
        im = ImageOps.invert(im)
    scores = model.predict(normalize(im), verbose=0)[0]
    for i in scores.argsort()[::-1][:3]:
        print(LABELS[i], f'{scores[i]:.2%}')
