"""LeNet на MNIST и целевые (targeted) adversarial-атаки.

Модуль вынесен из ноутбука, чтобы логику можно было протестировать (tests/)
и переиспользовать. Все изображения живут в пиксельном диапазоне [0, 1];
нормализация MNIST спрятана внутрь модели. Благодаря этому шум ``delta``
тоже измеряется в пикселях, а ограничение ``x + delta in [0, 1]``
означает «это всё ещё валидная картинка».
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def set_seed(seed: int) -> None:
    """Фиксирует все генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LeNet(nn.Module):
    """LeNet-5 (LeCun et al., 1998) в современном варианте: ReLU + MaxPool.

    Вход: тензор ``(N, 1, 28, 28)`` в диапазоне [0, 1]. Первая свёртка
    с ``padding=2`` превращает 28x28 в 32x32-эквивалент оригинальной статьи.
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),  # 6x28x28
            nn.ReLU(),
            nn.MaxPool2d(2),  # 6x14x14
            nn.Conv2d(6, 16, kernel_size=5),  # 16x10x10
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Возвращает логиты (N, 10). Нормализация делается внутри."""
        x = (x - MNIST_MEAN) / MNIST_STD
        return self.classifier(self.features(x))


def train_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer
) -> float:
    """Одна эпоха обучения; возвращает средний train-loss."""
    model.train()
    total_loss, total_n = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        total_n += len(y)
    return total_loss / total_n


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (истинные метки, предсказанные метки) по всему loader."""
    model.eval()
    ys, preds = [], []
    for x, y in loader:
        ys.append(y)
        preds.append(model(x).argmax(1))
    return torch.cat(ys).numpy(), torch.cat(preds).numpy()


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Перцентильный бутстреп-ДИ для среднего (например, доли верных ответов)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(
        np.quantile(means, 1 - alpha / 2)
    )


# ---------------------------------------------------------------------------
# Атаки. Все функции принимают батч x (N,1,28,28) в [0,1] и целевые классы
# target (N,) и возвращают шум delta той же формы, такой что x+delta в [0,1].
# ---------------------------------------------------------------------------


@dataclass
class AttackResult:
    """Результат атаки на батч."""

    delta: torch.Tensor  # обученный шум (N,1,28,28)
    success: torch.Tensor  # bool (N,): модель предсказала target
    steps: int  # сколько шагов оптимизации понадобилось


def _freeze(model: nn.Module) -> None:
    """Веса сети не обучаем: оптимизируем только шум."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


def fgsm_targeted(
    model: nn.Module, x: torch.Tensor, target: torch.Tensor, eps: float
) -> AttackResult:
    """Бейзлайн: один шаг targeted FGSM (Goodfellow et al., 2014).

    delta = -eps * sign(grad_x CE(f(x), target)) — шаг *против* градиента,
    чтобы уменьшить лосс по целевому классу.
    """
    _freeze(model)
    x_adv = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_adv), target)
    (grad,) = torch.autograd.grad(loss, x_adv)
    delta = (-eps * grad.sign()).clamp(-x, 1 - x)  # остаёмся в [0,1]
    with torch.no_grad():
        success = model(x + delta).argmax(1) == target
    return AttackResult(delta.detach(), success, 1)


def pgd_targeted(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    eps: float,
    alpha: float = 0.01,
    steps: int = 100,
) -> AttackResult:
    """Итеративная атака PGD с ограничением ||delta||_inf <= eps (Madry et al., 2017).

    Это тот же FGSM, но много маленьких шагов с проекцией обратно в eps-шар.
    """
    _freeze(model)
    delta = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        loss = F.cross_entropy(model(x + delta), target)
        (grad,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta -= alpha * grad.sign()
            delta.clamp_(-eps, eps)  # проекция в L_inf-шар
            delta.copy_(torch.max(torch.min(delta, 1 - x), -x))  # x+delta в [0,1]
    with torch.no_grad():
        success = model(x + delta).argmax(1) == target
    return AttackResult(delta.detach(), success, steps)


def train_noise(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    l2_weight: float = 0.05,
    lr: float = 0.01,
    steps: int = 300,
    kappa: float = 2.0,
    min_margin: float = 0.0,
) -> AttackResult:
    """Основной метод из задания: *обучаем* шум delta градиентным спуском (Adam).

    Как в style transfer из лекции, оптимизируемый параметр — не веса сети,
    а сам вход. Лосс в духе Carlini & Wagner (2017):

        loss = max(max_{j != t} z_j - z_t, -kappa) + l2_weight * ||delta||_2^2

    Первое слагаемое тянет логит целевого класса t выше всех остальных
    с запасом kappa (после достижения запаса оно перестаёт расти, и
    дальше работает только штраф), второе — держит шум маленьким.
    Ограничение [0,1] реализовано через clamp внутри forward.

    Для каждого объекта запоминаем самый маленький по L2 шум, который
    уже даёт целевой класс с запасом логита не меньше ``min_margin``
    (0 — достаточно просто попасть в класс; больше — нужна уверенность).
    """
    _freeze(model)
    delta = torch.zeros_like(x, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    best_delta = torch.zeros_like(x)
    best_norm = torch.full((len(x),), float("inf"))
    target_mask = F.one_hot(target, 10).bool()

    for step in range(1, steps + 1):
        x_adv = (x + delta).clamp(0, 1)
        logits = model(x_adv)
        target_logit = logits[target_mask]
        other_max = logits.masked_fill(target_mask, -1e9).max(1).values
        margin_loss = (other_max - target_logit).clamp(min=-kappa)
        l2 = (x_adv - x).flatten(1).pow(2).sum(1)
        loss = (margin_loss + l2_weight * l2).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            real_delta = (x + delta).clamp(0, 1) - x
            z = model(x + real_delta)
            z_t = z[target_mask]
            z_other = z.masked_fill(target_mask, -1e9).max(1).values
            ok = (z_t - z_other) > min_margin
            norm = real_delta.flatten(1).norm(dim=1)
            better = ok & (norm < best_norm)
            best_norm[better] = norm[better]
            best_delta[better] = real_delta[better]

    success = torch.isfinite(best_norm)
    if not success.all():
        logger.info("train_noise: %d/%d без успеха", int((~success).sum()), len(x))
    return AttackResult(best_delta, success, steps)


def perturbation_stats(delta: torch.Tensor) -> dict[str, np.ndarray]:
    """Нормы шума по объектам: L2, L_inf и доля изменённых пикселей (L0)."""
    flat = delta.flatten(1)
    return {
        "l2": flat.norm(dim=1).numpy(),
        "linf": flat.abs().max(1).values.numpy(),
        "l0_frac": (flat.abs() > 1e-3).float().mean(1).numpy(),
    }
