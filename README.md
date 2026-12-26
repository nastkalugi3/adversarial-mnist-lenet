# ДЗ «Компьютерное зрение 3»: adversarial-шум для LeNet на MNIST

![Немного шума — и сеть ошибается](docs/cover.png)

**Цель.** Обучить LeNet на MNIST, взять картинку и *обучить* шум, после добавления которого сеть относит её к заданному другому классу (targeted attack).

**Результат (CPU, seed = 42):**
- LeNet: 98.69% на test (95% бутстреп-ДИ 98.47–98.91%).
- Картинка «7» + обученный шум → сеть видит «3» с p = 0.79; удалось перевести во все 9 других классов.
- На 500 тестовых картинках со случайной целью: обучаемый шум (C&W-лосс + L2) — 94.8% успеха, PGD ε=0.2 — 83.2%, FGSM ε=0.2 — 28.4%.
  На общих успехах у обучаемого шума L2 на 0.59 меньше, чем у PGD (95% ДИ 0.51–0.67).
- На вторую LeNet шум переносится плохо (в цель попадает 6.8%).

![Атака 7 → 3](figures/single_attack.png)

Ноутбук: [`hw_adversarial_mnist.ipynb`](hw_adversarial_mnist.ipynb)
([nbviewer](https://nbviewer.org/github/nastkalugi3/adversarial-mnist-lenet/blob/main/hw_adversarial_mnist.ipynb), если GitHub не отрисует).

## Структура
```
hw_adversarial_mnist.ipynb   # основной ноутбук с выводами (выполнен)
hw_adversarial_mnist.html    # тот же ноутбук для просмотра без Jupyter
src/adversarial.py           # LeNet, обучение, атаки FGSM / PGD / обучаемый шум
tests/test_adversarial.py    # pytest: инварианты атак
make_notebook.py             # генератор ноутбука из ячеек
figures/                     # графики, сохранённые ноутбуком
data/, models/               # MNIST и веса (создаются при запуске, в git не входят)
```

## Запуск
```bash
pip install -r requirements.txt
python -m pytest -q tests
jupyter nbconvert --to notebook --execute --inplace hw_adversarial_mnist.ipynb
```
MNIST скачивается автоматически. Полный прогон на 4 ядрах CPU — около 2 минут, GPU не нужен.
