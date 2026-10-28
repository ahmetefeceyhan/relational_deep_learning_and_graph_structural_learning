import pytest

from rewiring.eval.selection import Candidate, select_epochs, select_one_se

SEEDS = [101, 102, 103, 104, 105]


def cand(vals, cost=1.0, mem=0.0):
    return Candidate(scores=dict(zip(SEEDS, vals)), cost=cost, peak_mem=mem)


def test_clear_winner_is_chosen_even_if_expensive():
    d = select_one_se(
        {"good": cand([.80, .81, .82, .80, .81], cost=100),
         "bad": cand([.70, .71, .70, .72, .71], cost=1)},
        higher_is_better=True)
    assert d.chosen == "good" and d.tied == ["good"]


def test_tie_within_one_se_picks_cheapest():
    # Seed-eşli farklar gürültülü ve ortalaması küçük → eşit sayılmalı
    d = select_one_se(
        {"a": cand([.80, .75, .82, .70, .79], cost=50),
         "b": cand([.78, .77, .80, .72, .78], cost=10)},
        higher_is_better=True)
    assert set(d.tied) == {"a", "b"}
    assert d.chosen == "b"


def test_lower_is_better_direction():
    d = select_one_se(
        {"low": cand([1.0, 1.1, 1.0, 1.05, 1.0], cost=9),
         "high": cand([2.0, 2.1, 2.0, 2.05, 2.0], cost=1)},
        higher_is_better=False)
    assert d.best_by_mean == "low" and d.chosen == "low"


def test_equal_cost_tiebreak_by_memory_then_mean():
    d = select_one_se(
        {"a": cand([.8] * 5, cost=1, mem=4.0), "b": cand([.8] * 5, cost=1, mem=2.0)},
        higher_is_better=True)
    assert d.chosen == "b"


def test_mismatched_seeds_rejected():
    with pytest.raises(ValueError):
        select_one_se({"a": cand([.8] * 5),
                       "b": Candidate(scores={1: .8, 2: .8}, cost=1)}, True)


def test_select_epochs_smallest_within_one_se_on_noisy_plateau():
    # E=3'te platoya giriyor; sonrası seed'den bağımsız gürültü (gerçek val eğrisi gibi)
    import random

    rng = random.Random(0)
    base = [.60, .70, .80, .80, .80, .80, .80, .80]
    curves = {s: [v + rng.gauss(0, .01) for v in base] for s in SEEDS}
    d = select_epochs(curves, higher_is_better=True)
    assert d.chosen == "E3"


def test_select_epochs_does_not_chase_noise_maximum():
    # Monoton best-so-far ile seçilseydi en uzun E kazanırdı (düzeltilen hata)
    import random

    rng = random.Random(1)
    curves = {s: [.8 + rng.gauss(0, .02) for _ in range(30)] for s in SEEDS}
    d = select_epochs(curves, higher_is_better=True)
    assert int(d.chosen[1:]) < 30


def test_select_epochs_uses_common_length():
    curves = {s: [.6, .7, .8, .8] for s in SEEDS}
    curves[101] = [.6, .75]  # ıraksama ile erken durmuş
    d = select_epochs(curves, True)
    assert set(d.stats) == {"E1", "E2"}
