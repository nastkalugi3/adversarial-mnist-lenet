"""Собирает ноутбук домашнего задания из ячеек (markdown + code)."""

import sys

import nbformat as nbf

cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# ДЗ: Компьютерное зрение 3 — adversarial-шум для LeNet на MNIST

**Задание.**
1. Обучить LeNet на MNIST.
2. Взять картинку из MNIST.
3. Обучить шум, который при добавлении к картинке заставляет сеть ошибаться в пользу **другого, заданного** класса (targeted attack).

**Идея.** В лекции (style transfer) оптимизировали *входное изображение* при замороженной VGG. Здесь то же самое: веса LeNet заморожены,
обучаемый параметр — шум $\delta$ того же размера, что картинка. Минимизируем

$$\mathcal{L}(\delta) = \underbrace{\max\big(\max_{j\ne t} z_j(x+\delta) - z_t(x+\delta),\ -\kappa\big)}_{\text{логит целевого класса } t \text{ должен быть больше остальных}} + \lambda\,\lVert\delta\rVert_2^2,
\qquad x+\delta\in[0,1].$$

Это лосс Carlini & Wagner (2017): первое слагаемое «перетягивает» ответ на класс $t$, второе — держит шум незаметным.

**План и как проверяем каждый блок**

| Блок | Зачем | Проверка |
|---|---|---|
| 1. Данные | убедиться, что данные чистые, нет утечки train→test | размеры, баланс классов, диапазон, дубликаты между train и test |
| 2. LeNet | атакуемая модель | accuracy на test с 95% бутстреп-ДИ, анализ ошибок по классам |
| 3. Атака одной картинки | основная часть задания | предсказание на $x+\delta$ = целевой класс, норма шума |
| 4. Все 9 целей | показать, что работает для любого класса | 9/9 успехов |
| 5. Сравнение методов | бейзлайн FGSM vs PGD vs обучаемый шум на одних и тех же 500 картинках | доля успеха с ДИ, $L_2$, $L_\infty$ |
| 6. Перенос | шум «универсален» или подогнан под конкретную сеть? | доля успеха на второй LeNet с другим seed |

Код атак и модели вынесен в `src/adversarial.py` и покрыт тестами `tests/` (pytest).
""")

code(r"""
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path.cwd()))
from src.adversarial import (
    LeNet, bootstrap_ci, fgsm_targeted, perturbation_stats, pgd_targeted,
    predict, set_seed, train_epoch, train_noise,
)

SEED = 42
set_seed(SEED)
torch.set_num_threads(4)
DATA_DIR = Path("data")
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

print(f"Python {platform.python_version()}, torch {torch.__version__}, torchvision {torchvision.__version__}")
print("device: cpu")
""")

md(r"""
## 1. Данные: загрузка и проверка

`ToTensor()` переводит пиксели в $[0,1]$. Нормализацию (mean=0.1307, std=0.3081) делаем **внутри модели**,
чтобы шум жил в пространстве пикселей: тогда ограничение $x+\delta\in[0,1]$ означает «это по-прежнему валидная картинка»,
а нормы шума интерпретируются в долях яркости.

Разбиение: официальный train (60 000) → 55 000 обучение + 5 000 валидация (для контроля переобучения);
официальный test (10 000) не трогаем до финальной оценки.
""")

code(r"""
tfm = transforms.ToTensor()
train_full = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tfm)
test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tfm)

X_tr_raw, y_tr_raw = train_full.data, train_full.targets
X_te_raw, y_te_raw = test_set.data, test_set.targets
print("train:", tuple(X_tr_raw.shape), X_tr_raw.dtype, " test:", tuple(X_te_raw.shape))
print("диапазон пикселей:", X_tr_raw.min().item(), "…", X_tr_raw.max().item())
print("доли классов train:", np.round(np.bincount(y_tr_raw) / len(y_tr_raw), 3))
print("доли классов test: ", np.round(np.bincount(y_te_raw) / len(y_te_raw), 3))

# Проверка утечки: точные дубликаты изображений внутри train и между train и test
h_tr = {hash(img.numpy().tobytes()) for img in X_tr_raw}
h_te = [hash(img.numpy().tobytes()) for img in X_te_raw]
print("уникальных картинок в train:", len(h_tr), "из", len(X_tr_raw))
print("test-картинок, точно совпадающих с train:", sum(h in h_tr for h in h_te))
""")

code(r"""
g = torch.Generator().manual_seed(SEED)
perm = torch.randperm(len(train_full), generator=g)
train_set, val_set = Subset(train_full, perm[:55_000]), Subset(train_full, perm[55_000:])
train_loader = DataLoader(train_set, batch_size=128, shuffle=True, generator=g)
val_loader = DataLoader(val_set, batch_size=1000)
test_loader = DataLoader(test_set, batch_size=1000)
print(len(train_set), len(val_set), len(test_set))
""")

md(r"""
## 2. LeNet: обучение

LeNet-5 (LeCun et al., 1998): conv 5×5 (6) → pool → conv 5×5 (16) → pool → FC 120 → FC 84 → FC 10.
Используем современный вариант с ReLU и MaxPool вместо tanh и average pooling — обучается быстрее, архитектура та же.
Оптимизатор Adam (lr = 1e-3), 6 эпох. Ожидаем ~99% на test.
""")

code(r"""
def fit_lenet(seed: int, epochs: int = 6) -> tuple[LeNet, list[dict]]:
    # Обучает LeNet с заданным seed и возвращает модель и историю метрик
    set_seed(seed)
    model = LeNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(train_set, batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = train_epoch(model, loader, opt)
        y_val, p_val = predict(model, val_loader)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_acc": (y_val == p_val).mean()})
        print(f"seed={seed} epoch {epoch}: train_loss={tr_loss:.4f} val_acc={history[-1]['val_acc']:.4f} ({time.time()-t0:.0f}s)")
    return model, history

model, history = fit_lenet(SEED)
torch.save(model.state_dict(), MODEL_DIR / "lenet_seed42.pt")
""")

code(r"""
y_test, p_test = predict(model, test_loader)
correct = (y_test == p_test).astype(float)
lo, hi = bootstrap_ci(correct)
print(f"Test accuracy: {correct.mean():.4f}  (95% бутстреп-ДИ {lo:.4f}–{hi:.4f}), ошибок: {int((1-correct).sum())} из {len(correct)}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
ep = [h["epoch"] for h in history]
axes[0].plot(ep, [h["train_loss"] for h in history], marker="o", color="#3b6ea8")
axes[0].set(title="Train loss монотонно падает", xlabel="эпоха", ylabel="cross-entropy")
axes[1].plot(ep, [h["val_acc"] for h in history], marker="o", color="#3b6ea8")
axes[1].set(title=f"Val accuracy выходит на плато ≈{history[-1]['val_acc']:.3f}", xlabel="эпоха", ylabel="accuracy")
plt.tight_layout(); plt.savefig(FIG_DIR / "training.png"); plt.show()
""")

md(r"""
### Анализ ошибок LeNet

Где модель ошибается сама по себе (до всяких атак): ошибка по классам и самые частые пары «истина → предсказание».
""")

code(r"""
err_by_class = [(1 - correct[y_test == c]).mean() for c in range(10)]
cm = np.zeros((10, 10), dtype=int)
np.add.at(cm, (y_test, p_test), 1)
off = cm.copy(); np.fill_diagonal(off, 0)
top_pairs = sorted(((off[i, j], i, j) for i in range(10) for j in range(10) if off[i, j]), reverse=True)[:5]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
worst = int(np.argmax(err_by_class))
colors = ["#c0504d" if c == worst else "#9aa5b1" for c in range(10)]
axes[0].bar(range(10), np.array(err_by_class) * 100, color=colors)
axes[0].set(title=f"Чаще всего ошибается на цифре {worst}", xlabel="истинный класс", ylabel="ошибка, %", xticks=range(10))
axes[1].axis("off")
axes[1].table(cellText=[[f"{i} → {j}", n] for n, i, j in top_pairs],
              colLabels=["истина → прогноз", "кол-во"], loc="center").scale(1, 1.4)
axes[1].set_title("Топ-5 путаемых пар (test)")
plt.tight_layout(); plt.savefig(FIG_DIR / "errors.png"); plt.show()

wrong_idx = np.where(correct == 0)[0][:10]
fig, axes = plt.subplots(1, 10, figsize=(12, 1.6))
for ax, i in zip(axes, wrong_idx):
    ax.imshow(test_set[i][0][0], cmap="gray"); ax.axis("off")
    ax.set_title(f"{y_test[i]}→{p_test[i]}", fontsize=9)
plt.suptitle("Примеры ошибок: многие цифры неоднозначны и для человека", y=1.08); plt.show()
""")

md(r"""
## 3. Обучаем шум для одной картинки

Берём первую картинку тестовой выборки и выбираем целевой класс. Модель на ней уверена в правильном ответе — значит, атака не
«дожимает» пограничный пример. Шум $\delta$ обучаем Adam'ом (lr = 0.01, 300 шагов, $\lambda=0.05$, запас $\kappa=2$);
в процессе запоминаем **наименьший по $L_2$** шум, который даёт целевой класс.

Два режима:
* `min_margin=0` — минимальный шум: картинка ровно «перешагивает» границу класса, но уверенность сети в целевом классе низкая;
* `min_margin=1.5` — требуем, чтобы логит цели превосходил остальные на 1.5: сеть *уверенно* видит целевой класс, шума нужно чуть больше.

Для демонстрации используем второй режим, первый — для сравнения.
""")

code(r"""
IMG_IDX, TARGET = 0, 3
x0, y0 = test_set[IMG_IDX]
x0 = x0.unsqueeze(0)
with torch.no_grad():
    p_orig = F.softmax(model(x0), 1)[0]
print(f"Истинный класс: {y0}, предсказание: {p_orig.argmax().item()} (p = {p_orig.max():.4f})")

res_min = train_noise(model, x0, torch.tensor([TARGET]), min_margin=0.0)
with torch.no_grad():
    p_min = F.softmax(model(x0 + res_min.delta), 1)[0]
print(f"Минимальный шум: предсказание={p_min.argmax().item()} (p = {p_min.max():.3f}), L2 = {perturbation_stats(res_min.delta)['l2'][0]:.3f}")

t0 = time.time()
res = train_noise(model, x0, torch.tensor([TARGET]), min_margin=1.5)
x_adv = x0 + res.delta
with torch.no_grad():
    p_adv = F.softmax(model(x_adv), 1)[0]
st = perturbation_stats(res.delta)
print(f"Атака {y0} → {TARGET}: успех={bool(res.success[0])}, предсказание={p_adv.argmax().item()} (p = {p_adv.max():.4f}), {time.time()-t0:.1f}s")
print(f"Норма шума: L2 = {st['l2'][0]:.3f}, L_inf = {st['linf'][0]:.3f} (в долях яркости), изменено пикселей: {st['l0_frac'][0]:.0%}")
""")

code(r"""
def show_attack(x, delta, p_before, p_after, true_cls, target_cls, fname=None):
    # Оригинал | шум (в своей шкале, синий/красный = -/+) | атакованная картинка | вероятности до и после
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw={"width_ratios": [1, 1.15, 1, 1.6]})
    axes[0].imshow(x[0, 0], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Оригинал: «{p_before.argmax().item()}», p={p_before.max():.3f}")
    m = delta.abs().max().item()
    im = axes[1].imshow(delta[0, 0], cmap="RdBu_r", vmin=-m, vmax=m)
    axes[1].set_title(f"Обученный шум (L∞={m:.2f})")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].imshow((x + delta)[0, 0], cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Оригинал + шум: «{p_after.argmax().item()}», p={p_after.max():.3f}")
    for ax in axes[:3]:
        ax.axis("off")
    w = 0.4
    axes[3].bar(np.arange(10) - w/2, p_before.numpy(), w, color="#9aa5b1", label="до")
    axes[3].bar(np.arange(10) + w/2, p_after.numpy(), w, color="#c0504d", label="после")
    axes[3].set(xticks=range(10), xlabel="класс", ylabel="вероятность", ylim=(0, 1.05),
                title=f"Вероятность перешла с «{true_cls}» на «{target_cls}»")
    axes[3].legend(frameon=False)
    plt.tight_layout()
    if fname:
        plt.savefig(FIG_DIR / fname)
    plt.show()

show_attack(x0, res.delta, p_orig, p_adv, y0, TARGET, "single_attack.png")
""")

md(r"""
**Что видно.** Для человека картинка осталась той же цифрой, а сеть уверенно видит другой класс.
Шум не случайный: он структурирован и сосредоточен около штрихов — оптимизатор «дорисовывает» и «стирает» фрагменты,
характерные для целевого класса, ровно настолько, насколько нужно этой конкретной сети.
""")

md(r"""
## 4. Тот же оригинал — во все 9 других классов

Проверяем, что метод работает для любого целевого класса, а не только для удобной пары. Все 9 атак считаются одним батчем.
""")

code(r"""
targets = torch.tensor([c for c in range(10) if c != y0])
xs = x0.repeat(len(targets), 1, 1, 1)
res_all = train_noise(model, xs, targets, min_margin=1.5)
with torch.no_grad():
    probs_all = F.softmax(model(xs + res_all.delta), 1)
st_all = perturbation_stats(res_all.delta)

fig, axes = plt.subplots(2, 9, figsize=(14, 3.9), gridspec_kw={"hspace": 0.2})
m = res_all.delta.abs().max().item()
for k, t in enumerate(targets.tolist()):
    axes[0, k].imshow((xs + res_all.delta)[k, 0], cmap="gray", vmin=0, vmax=1)
    axes[0, k].set_title(f"→{t}: p={probs_all[k, t]:.2f}", fontsize=9)
    axes[1, k].imshow(res_all.delta[k, 0], cmap="RdBu_r", vmin=-m, vmax=m)
    axes[1, k].set_title(f"L2={st_all['l2'][k]:.2f}", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
n_ok = int(res_all.success.sum())
easiest = targets[int(np.argmin(st_all['l2']))].item(); hardest = targets[int(np.argmax(st_all['l2']))].item()
plt.suptitle(f"«{y0}» удалось превратить в {n_ok}/9 классов; проще всего в «{easiest}», труднее всего в «{hardest}» (верх — картинки, низ — шум)")
plt.savefig(FIG_DIR / "all_targets.png", bbox_inches="tight"); plt.show()
""")

md(r"""
## 5. Сравнение методов на одинаковых условиях

Одна картинка — это иллюстрация, а не результат. Сравниваем методы на **одних и тех же 500 тестовых картинках**
(только правильно классифицированные, чтобы атака не «пользовалась» готовой ошибкой) с **одними и теми же**
случайными целевыми классами $t\ne y$:

* **FGSM** (бейзлайн, Goodfellow et al., 2014) — один шаг по знаку градиента, $\lVert\delta\rVert_\infty=\varepsilon$;
* **PGD** (Madry et al., 2017) — 100 маленьких шагов с проекцией в шар $\lVert\delta\rVert_\infty\le\varepsilon$;
* **обучаемый шум (C&W-лосс + $L_2$)** — наш основной метод, без жёсткого бюджета, но со штрафом за норму.

Метрики: доля успеха (предсказан именно целевой класс) с 95% бутстреп-ДИ, средние $L_2$ и $L_\infty$ шума **по успешным атакам**,
время. $\varepsilon=0.1$ и $0.2$ — типичные бюджеты для MNIST в литературе.
""")

code(r"""
rng = np.random.default_rng(SEED)
ok_idx = np.where(correct == 1)[0]
bench_idx = rng.choice(ok_idx, size=500, replace=False)
Xb = torch.stack([test_set[i][0] for i in bench_idx])
Yb = torch.tensor(y_test[bench_idx])
Tb = (Yb + torch.tensor(rng.integers(1, 10, size=500))) % 10  # случайный класс != истинного
assert (Tb != Yb).all()

methods = {
    "FGSM, ε=0.1": lambda: fgsm_targeted(model, Xb, Tb, eps=0.1),
    "FGSM, ε=0.2": lambda: fgsm_targeted(model, Xb, Tb, eps=0.2),
    "PGD, ε=0.1": lambda: pgd_targeted(model, Xb, Tb, eps=0.1),
    "PGD, ε=0.2": lambda: pgd_targeted(model, Xb, Tb, eps=0.2),
    "Обучаемый шум (C&W+L2)": lambda: train_noise(model, Xb, Tb),
    "Обучаемый шум, запас 1.5": lambda: train_noise(model, Xb, Tb, min_margin=1.5),
}
rows, results = [], {}
for name, run in methods.items():
    t0 = time.time(); r = run(); dt = time.time() - t0
    results[name] = r
    s = r.success.numpy().astype(float); lo, hi = bootstrap_ci(s)
    stt = perturbation_stats(r.delta[r.success]) if r.success.any() else {"l2": [np.nan], "linf": [np.nan]}
    rows.append([name, f"{s.mean():.1%} [{lo:.1%}; {hi:.1%}]", f"{np.mean(stt['l2']):.2f}", f"{np.mean(stt['linf']):.2f}", f"{dt:.1f}"])

header = ["Метод", "Успех, % [95% ДИ]", "ср. L2", "ср. L∞", "время, с"]
widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
for row in [header] + rows:
    print("  ".join(str(x).ljust(w) for x, w in zip(row, widths)))

# Честное сравнение норм: средние выше посчитаны по РАЗНЫМ подмножествам (каждый метод — по своим успехам).
# Сравним L2 на картинках, где успешны оба метода.
a, b = results["PGD, ε=0.2"], results["Обучаемый шум (C&W+L2)"]
common = a.success & b.success
l2_a = perturbation_stats(a.delta[common])["l2"]; l2_b = perturbation_stats(b.delta[common])["l2"]
diff = l2_a - l2_b
d_lo, d_hi = bootstrap_ci(diff)
print(f"\nОбщие успехи PGD ε=0.2 и обучаемого шума: {int(common.sum())} картинок")
print(f"ср. L2: PGD {l2_a.mean():.2f} vs обучаемый шум {l2_b.mean():.2f}; разница {diff.mean():.2f} [95% ДИ {d_lo:.2f}; {d_hi:.2f}]")
print(f"доля изменённых пикселей: PGD {perturbation_stats(a.delta[common])['l0_frac'].mean():.0%} vs обучаемый шум {perturbation_stats(b.delta[common])['l0_frac'].mean():.0%}")
""")

code(r"""
names = list(results)
succ = [results[n].success.float().mean().item() * 100 for n in names]
l2 = [perturbation_stats(results[n].delta[results[n].success])["l2"].mean() if results[n].success.any() else 0 for n in names]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
col = ["#9aa5b1"] * 4 + ["#c0504d", "#e3a19f"]
axes[0].barh(names, succ, color=col); axes[0].invert_yaxis()
axes[0].set(xlabel="доля успешных targeted-атак, %", xlim=(0, 105),
            title="Стабильно попадают в цель только PGD ε=0.2 и обучаемый шум")
for i, v in enumerate(succ):
    axes[0].text(v + 1, i, f"{v:.0f}%", va="center")
axes[1].barh(names, l2, color=col); axes[1].invert_yaxis()
axes[1].set(xlabel="средняя L2-норма шума (успешные атаки)",
            title="Средние L2 по своим успехам — сравнивать с осторожностью")
axes[1].set_yticklabels([])
plt.tight_layout(); plt.savefig(FIG_DIR / "methods.png"); plt.show()
""")

md(r"""
### Анализ ошибок атаки: какие пары «истина → цель» даются труднее

Для основного метода смотрим среднюю $L_2$-норму нужного шума по истинному классу и по целевому классу.
Большая норма = классы далеки друг от друга «с точки зрения сети».
""")

code(r"""
r = results["Обучаемый шум (C&W+L2)"]
l2_all = perturbation_stats(r.delta)["l2"]
l2_all[~r.success.numpy()] = np.nan
by_src = [np.nanmean(l2_all[Yb.numpy() == c]) for c in range(10)]
by_tgt = [np.nanmean(l2_all[Tb.numpy() == c]) for c in range(10)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for ax, vals, lab in [(axes[0], by_src, "истинный класс"), (axes[1], by_tgt, "целевой класс")]:
    hard = int(np.nanargmax(vals)); easy = int(np.nanargmin(vals))
    ax.bar(range(10), vals, color=["#c0504d" if c == hard else "#9aa5b1" for c in range(10)])
    ax.set(xticks=range(10), xlabel=lab, title=f"труднее всего: {hard}, легче всего: {easy}")
axes[0].set_ylabel("средняя L2 шума")
plt.suptitle("Сколько шума нужно в зависимости от класса (500 картинок; различия между классами умеренные)")
plt.tight_layout(); plt.savefig(FIG_DIR / "attack_by_class.png", bbox_inches="tight"); plt.show()
print(f"Успех основного метода: {int(r.success.sum())}/{len(r.success)}; медиана L2 = {np.nanmedian(l2_all):.2f}, 95-й перцентиль = {np.nanpercentile(l2_all, 95):.2f}")
""")

md(r"""
## 6. Переносится ли шум на другую сеть?

Обучаем вторую LeNet с другим seed (та же архитектура и данные) и подаём ей те же атакованные картинки.
Если шум «понятен» любой сети — это свойство данных; если нет — шум подогнан под конкретные веса.
Смотрим две доли: (а) вторая сеть предсказывает именно целевой класс; (б) вторая сеть просто ошибается.
""")

code(r"""
model_b, _ = fit_lenet(seed=7)
torch.save(model_b.state_dict(), MODEL_DIR / "lenet_seed7.pt")
_, pb = predict(model_b, test_loader)
print(f"Test accuracy второй модели: {(pb == y_test).mean():.4f}")

rows_t = []
for name in ["PGD, ε=0.2", "Обучаемый шум (C&W+L2)"]:
    r = results[name]
    xa = (Xb + r.delta)[r.success]
    with torch.no_grad():
        pred_b = model_b(xa).argmax(1)
    hit = (pred_b == Tb[r.success]).float().numpy(); miss = (pred_b != Yb[r.success]).float().numpy()
    rows_t.append((name, hit.mean(), bootstrap_ci(hit), miss.mean(), bootstrap_ci(miss)))
for name, h, (hl, hh), m_, (ml, mh) in rows_t:
    print(f"{name:26s} перенос в цель: {h:.1%} [{hl:.1%}; {hh:.1%}]   вторая сеть ошибается: {m_:.1%} [{ml:.1%}; {mh:.1%}]")
""")

md(r"""
## 7. Итоги

Числа взяты из выполненного ноутбука (CPU, seed = 42; повторный запуск дал те же значения).

| Вариант | Метрики (500 картинок, случайная цель $t\ne y$) | Вывод |
|---|---|---|
| FGSM, ε = 0.1 / 0.2 (бейзлайн) | успех 3.8% / 28.4% | одного шага по градиенту мало, чтобы попасть в *заданный* класс |
| PGD, ε = 0.1 | успех 10.8% [8.2; 13.6] | при бюджете 0.1 на пиксель LeNet в основном устойчива |
| PGD, ε = 0.2 | успех 83.2% [79.6; 86.4], L2 = 3.92, меняет ~70% пикселей | работает, но шум «размазан» по всей картинке |
| **Обучаемый шум (C&W + L2)** | **успех 94.8% [92.8; 96.6]**; на общих успехах с PGD L2 = 3.33 vs 3.92 (разница 0.59, ДИ 0.51–0.67), меняет ~18% пикселей | лучший по успеху и по L2; шум сосредоточен на штрихах цифры, но отдельные пиксели меняются сильнее (L∞ ≈ 0.7) |
| Обучаемый шум, запас 1.5 | успех 93.2%, L2 = 3.69 | уверенный ответ сети в целевом классе почти не стоит дополнительного шума |

* **LeNet**: 98.69% на test (95% ДИ 98.47–98.91%), 131 ошибка из 10 000; утечки train→test нет (0 точных дубликатов).
* **Задание выполнено**: картинка «7» из test после добавления обученного шума классифицируется как «3» с p = 0.79
  (без запаса — p = 0.39 при L2 = 2.89); то же удалось для всех 9 других классов.
* **Итоговый выбор — обучаемый шум с C&W-лоссом**: он явно минимизирует норму, поэтому достигает цели чаще и меньшим шумом, чем PGD.
  Ему нужно ~15 с на 500 картинок против ~4 с у PGD — на MNIST это несущественно.
* **Перенос плохой у обоих методов**: на второй LeNet (seed = 7) в заданный класс попадают лишь 6.8% (обучаемый шум) и 10.6% (PGD)
  атакованных картинок; ошибается вторая сеть в 19.0% и 14.9% случаев. Шум подогнан под конкретные веса,
  а не «рисует» другую цифру — поэтому для человека картинка остаётся прежней.

**Ограничения.** Атаки white-box (известны веса и градиенты); одна архитектура и один датасет; гиперпараметры атаки
($\lambda$, lr, 300 шагов) не подбирались по сетке — взяты разумные значения, бюджеты ε — типичные для MNIST.
5.2% картинок основной метод за 300 шагов не перевёл в цель: при большем числе шагов или меньшем $\lambda$ доля, вероятно, выросла бы
(не проверялось, чтобы не подгонять атаку под эту же выборку).

**Что можно сделать дальше.** Adversarial training (дообучение на PGD-примерах) и повторная оценка устойчивости;
универсальный шум (один $\delta$ на все картинки); black-box-атака через суррогатную модель.

**Источники.** LeCun et al., 1998, *Gradient-based learning applied to document recognition* (LeNet);
Szegedy et al., 2013, *Intriguing properties of neural networks*; Goodfellow et al., 2014, *Explaining and harnessing adversarial examples* (FGSM);
Madry et al., 2017, *Towards deep learning models resistant to adversarial attacks* (PGD);
Carlini & Wagner, 2017, *Towards evaluating the robustness of neural networks*;
PyTorch tutorial «Adversarial Example Generation» (https://pytorch.org/tutorials/beginner/fgsm_tutorial.html).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
