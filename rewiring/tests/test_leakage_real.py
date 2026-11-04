"""V0 hattında zaman sızıntısı kontrolü, gerçek rel-f1 verisiyle.

Eksik değer düzeltmesiyle canlanan sütunlar (`results.position` vb.) görev hedefleriyle doğrudan
ilişkili. Bu yüzden örneklenen hiçbir satırın zamanı, bağlı olduğu seed'in zamanını geçmemeli.
Test split'i bilerek kullanılmaz (pilot protokolü §3).
"""

from pathlib import Path

import pytest
import torch
from relbench import load_dataset
from relbench.modeling.graph import get_node_train_table_input
from torch_frame.config.text_embedder import TextEmbedderConfig

from rewiring.data.missing import STRATEGY_MEDIAN_MODE_MASK, make_graph, stable_stype_proposal
from rewiring.data.temporal_sampler import TemporalHeteroLoader
from rewiring.data.text_embedder import GloveTextEmbedding

CACHE_ROOT = Path(__file__).resolve().parents[2] / ".cache" / "relbench_examples" / "rel-f1"
BATCHES_PER_CASE = 5

pytestmark = pytest.mark.skipif(not CACHE_ROOT.exists(), reason="rel-f1 cache'i yok")


@pytest.fixture(scope="module")
def graph():
    dataset = load_dataset("rel-f1")
    db = dataset.get_db()
    data, _, _ = make_graph(
        db,
        col_to_stype_dict=stable_stype_proposal(db),
        text_embedder_cfg=TextEmbedderConfig(text_embedder=GloveTextEmbedding(device="cpu"), batch_size=256),
        cache_root=CACHE_ROOT,
        remove_columns=[],
        train_cutoff=dataset.val_timestamp,
        strategy=STRATEGY_MEDIAN_MODE_MASK,
    )
    return dataset, data


@pytest.mark.parametrize("task_name", ["driver-top3", "driver-dnf", "driver-position"])
@pytest.mark.parametrize("split", ["train", "val"])
@pytest.mark.parametrize("temporal_strategy", ["uniform", "last"])
def test_no_sampled_row_is_newer_than_its_seed(graph, task_name, split, temporal_strategy):
    dataset, data = graph
    task = dataset.load_task(task_name)
    table_input = get_node_train_table_input(table=task.get_table(split), task=task)
    entity_table = table_input.nodes[0]
    # Graf seed'lerden yeni satırlar içermiyorsa test hiçbir şey sınamıyor demektir.
    assert data["results"].time.max() > table_input.time.min()

    torch.manual_seed(0)
    loader = TemporalHeteroLoader(
        data,
        num_neighbors=[64, 32],
        time_attr="time",
        input_nodes=table_input.nodes,
        input_time=table_input.time,
        transform=table_input.transform,
        batch_size=256,
        temporal_strategy=temporal_strategy,
        shuffle=True,
        num_workers=0,
    )
    checked = 0
    for i, batch in enumerate(loader):
        if i == BATCHES_PER_CASE:
            break
        seed_time = batch[entity_table].seed_time
        for node_type in batch.node_types:
            if "time" not in batch[node_type] or batch[node_type].time.numel() == 0:
                continue
            allowed = seed_time[batch[node_type].batch]
            newest_excess = (batch[node_type].time - allowed).max().item()
            assert newest_excess <= 0, f"{task_name}/{split}/{node_type}: seed'den yeni satır"
            checked += batch[node_type].time.numel()
    assert checked > 0
