"""Проверки инвариантов атак: формы, диапазоны, согласованность флага success."""

import torch

from src.adversarial import (
    LeNet,
    bootstrap_ci,
    fgsm_targeted,
    pgd_targeted,
    set_seed,
    train_noise,
)


def _setup():
    set_seed(0)
    model = LeNet()
    x = torch.rand(8, 1, 28, 28)
    target = torch.randint(0, 10, (8,))
    return model, x, target


def test_lenet_output_shape():
    model, x, _ = _setup()
    assert model(x).shape == (8, 10)


def test_fgsm_respects_eps_and_pixel_range():
    model, x, t = _setup()
    res = fgsm_targeted(model, x, t, eps=0.1)
    assert res.delta.abs().max() <= 0.1 + 1e-6
    adv = x + res.delta
    assert adv.min() >= -1e-6 and adv.max() <= 1 + 1e-6


def test_pgd_respects_eps_and_pixel_range():
    model, x, t = _setup()
    res = pgd_targeted(model, x, t, eps=0.05, steps=10)
    assert res.delta.abs().max() <= 0.05 + 1e-6
    adv = x + res.delta
    assert adv.min() >= -1e-6 and adv.max() <= 1 + 1e-6


def test_train_noise_success_flag_matches_prediction():
    model, x, t = _setup()
    res = train_noise(model, x, t, steps=200, lr=0.1, l2_weight=0.0)
    adv = x + res.delta
    assert adv.min() >= -1e-6 and adv.max() <= 1 + 1e-6
    with torch.no_grad():
        pred = model(adv).argmax(1)
    assert torch.equal(pred[res.success], t[res.success])
    assert res.success.any()  # необученную сеть обмануть легко


def test_model_weights_not_changed_by_attack():
    model, x, t = _setup()
    before = [p.clone() for p in model.parameters()]
    train_noise(model, x, t, steps=5)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_bootstrap_ci_contains_mean():
    import numpy as np

    v = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    lo, hi = bootstrap_ci(v)
    assert lo <= v.mean() <= hi
