from common import ROOT, normalize, keras
import matplotlib.pyplot as plt
import pandas as pd

keras.utils.set_random_seed(3)
(x, y), _ = keras.datasets.fashion_mnist.load_data()
L = keras.layers
model = keras.Sequential([
    L.Input((28, 28, 1)),
    L.Conv2D(16, 3, activation='relu'), L.MaxPooling2D(),
    L.Conv2D(32, 3, activation='relu'), L.MaxPooling2D(),
    L.Flatten(), L.Dense(64, activation='relu'), L.Dropout(.25),
    L.Dense(10, activation='softmax')
])
model.compile('adam', 'sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()
save = keras.callbacks.ModelCheckpoint(ROOT / 'fashion.keras',
    monitor='val_accuracy', mode='max', save_best_only=True)
history = model.fit(normalize(x), y, epochs=6, batch_size=128,
                    validation_split=.1, callbacks=[save], verbose=2)
df = pd.DataFrame(history.history, index=range(1, 7))
df.to_csv(ROOT / 'history.csv', index_label='epoch')
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
for ax, key, label in zip(axes, ['accuracy', 'loss'], ['Доля верных ответов', 'Потери']):
    for prefix, name in [('', 'Обучение'), ('val_', 'Валидация')]:
        ax.plot(df.index, df[prefix + key], 'o-', label=name)
    ax.set(xlabel='Эпоха', ylabel=label)
    ax.legend()
    ax.grid(alpha=.25)
fig.savefig(ROOT / 'training.png', dpi=180)
