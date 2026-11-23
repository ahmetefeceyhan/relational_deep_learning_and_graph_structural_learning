import torch
from torch_geometric.data import HeteroData

from rewiring.data.temporal_sampler import TemporalHeteroLoader


def _graph():
    # 1 tohum düğümü (a0, t=10); 6 komşu b0..b5, zamanları 1..6 ve 11 (gelecek, sızıntı)
    d = HeteroData()
    d["a"].num_nodes = 1
    d["a"].tf = torch.zeros(1, 1)
    d["a"].time = torch.tensor([10])
    times = torch.tensor([1, 2, 3, 4, 5, 6, 11])
    d["b"].num_nodes = len(times)
    d["b"].tf = torch.arange(len(times)).view(-1, 1).float()
    d["b"].time = times
    src = torch.zeros(len(times), dtype=torch.long)
    dst = torch.arange(len(times))
    d["a", "to", "b"].edge_index = torch.stack([src, dst])
    d["b", "rev", "a"].edge_index = torch.stack([dst, src])
    return d


def _sample(strategy, seed=0):
    torch.manual_seed(seed)
    loader = TemporalHeteroLoader(
        _graph(), num_neighbors=[3], time_attr="time", input_nodes=("a", torch.tensor([0])),
        input_time=torch.tensor([10]), transform=None, batch_size=1, temporal_strategy=strategy)
    return next(iter(loader))


def test_last_picks_most_recent_valid_neighbors():
    for s in range(5):
        b = _sample("last", s)
        assert sorted(b["b"].n_id.tolist()) == [3, 4, 5]  # t=4,5,6 (t=11 hariç)


def test_uniform_never_leaks_future_and_respects_fanout():
    seen = set()
    for s in range(30):
        ids = _sample("uniform", s)["b"].n_id.tolist()
        assert len(ids) == 3 and 6 not in ids
        seen |= set(ids)
    assert len(seen) > 3  # gerçekten rastgele


def test_last_includes_event_at_exactly_seed_time():
    """`time <= seed_time` (PyG/RelBench ile aynı): t anındaki olay görünür ve `last` onu öne alır.

    Bu sızıntı değildir çünkü RelBench etiket penceresi (t, t+δ]'dir (`test_label_window_real.py`).
    """
    d = _graph()
    d["b"].time = torch.tensor([1, 2, 3, 4, 5, 10, 11])  # b5 tam seed zamanında
    torch.manual_seed(0)
    loader = TemporalHeteroLoader(
        d, num_neighbors=[1], time_attr="time", input_nodes=("a", torch.tensor([0])),
        input_time=torch.tensor([10]), transform=None, batch_size=1, temporal_strategy="last")
    assert next(iter(loader))["b"].n_id.tolist() == [5]
