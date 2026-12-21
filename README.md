# Системы искусственного интеллекта

Байрамгельдыев Азим, УПАСбд-42 · УлГТУ · Вариант 8

[Задания курса](https://github.com/ulstu/ml/tree/0fd80a8b3d2898877f1d7cf44d951c6c829dd18a/ml_course_ru/assignments/ml)

| ЛР | Код | Результат | Отчёт |
|---|---|---|---|
| 1 | [Анализ пассажиров «Титаника»](lab01/Lab01.ipynb) | 8 ответов с выполненными ячейками | [Word](lab01/Отчёт_ЛР1.docx) |
| 2 | [Функция двух аргументов](lab02/lab02.py) | 3 136 строк после отбора из 4 225 | [Word](lab02/Отчёт_ЛР2.docx) |
| 3 | [Линейная регрессия](lab03/lab03.py) | Ridge, α = 10, тестовый R² = 0,602 | [Word](lab03/Отчёт_ЛР3.docx) |
| 4 | [Распознавание упражнений](lab04/lab04.py) | MLP 87,44 %, Perceptron 64,83 % | [Word](lab04/Отчёт_ЛР4.docx) |
| 5 | [Кластеризация SMS](lab05/lab05.py) | GMM с диагональной ковариацией, ARI = 0,858 | [Word](lab05/Отчёт_ЛР5.docx) |
| 6 | [Обучение CNN](lab06/train.py) и [проверка](lab06/check.py) | 8 896 верных ответов из 10 000 | [Word](lab06/Отчёт_ЛР6.docx) |

## Запуск

Проверено на Python 3.12. Из корня репозитория в терминале macOS или Linux выполните команды ниже. В Windows для активации используйте `.venv\Scripts\activate` в cmd.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lab02/lab02.py --no-show
python lab03/lab03.py
python lab04/lab04.py
python lab05/lab05.py
python lab06/check.py --image lab06/sample.png
python lab06/check.py --test
```

Для просмотра ЛР 1 достаточно открыть блокнот на GitHub. Для повторного запуска в Jupyter установите `python -m pip install jupyterlab` и выполните `jupyter lab lab01/Lab01.ipynb`. В ЛР 2 без флага `--no-show` откроются окна с графиками. По формуле варианта 8 принято x = x₁, поэтому результат не зависит от x₂.

В ЛР 6 программа проверки использует готовую модель. Тест и обучение при первом запуске скачивают Fashion-MNIST. Для повторного обучения запустите `python lab06/train.py`, затем повторите проверку с `--test`. Это обновит модель, историю и результаты. Метрики при повторном обучении могут немного отличаться. Для своего файла укажите путь после `--image`, для тёмного предмета на светлом фоне добавьте `--invert`.

## Данные и авторство

1. [Блокнот и Titanic](https://github.com/ulstu/ml/tree/master/ml_course_ru/assignments/ml) из курса УлГТУ. Автор исходного блокнота Yury Kashnitsky, лицензия [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Добавлены решения и результаты. Изменённый блокнот распространяется на тех же условиях.
2. Сетка и значения функции создаются программой.
3. M. Redmond. [Communities and Crime](https://archive.ics.uci.edu/dataset/183/communities+and+crime), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
4. E. Velloso et al. Qualitative Activity Recognition of Weight Lifting Exercises, 2013. Из [исходного CSV](https://d396qusza40orc.cloudfront.net/predmachlearn/pml-training.csv) сохранены 52 полностью заполненных измерительных столбца, номер окна и класс.
5. T. Almeida, J. Gómez Hidalgo, A. Yamakami. Contributions to the Study of SMS Spam Filtering, 2011. [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), [страница авторов](http://www.dt.fee.unicamp.br/~tiago/smsspamcollection/). В репозиторий включены вычисленные признаки без текстов сообщений. Для их пересчёта поместите файл SMSSpamCollection из архива UCI в lab05.
6. H. Xiao, K. Rasul, R. Vollgraf. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), 2017, MIT. В задании № 6 перечень вариантов отсутствует.

Оформление отчётов основано на [примере ZinLak](https://github.com/ZinLak/AI-ML).
