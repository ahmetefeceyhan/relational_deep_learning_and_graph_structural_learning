"""Task 0.2: Şema grafını doğrula ve hop dağılımını ölç.

plan.md §1'deki FK grafı iddiasını kodla teyit eder:
  - drivers -> results -> races -> circuits zincirinin 3-hop olduğu
  - her hop seviyesindeki (k=1..4) ortalama aday düğüm sayısı (b^k büyümesi)

Şema-seviyesi analiz (Karar D4): tablo düzeyinde FK grafı üzerinde BFS,
örnek-seviyesi (instance-level) değil.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

from relbench import load_dataset

DATASET_SPEC = "stanford-star/relbench-v1/rel-f1"
ENTITY_TABLE = "drivers"  # driver-top3 görevinin hedef tablosu
TARGET_TABLE_OF_INTEREST = "circuits"  # tezin önkoşulu: 3-hop'ta olmalı


def build_schema_graph(db) -> dict[str, set[str]]:
    """Tablo-seviyesi FK grafını yönsüz komşuluk listesi olarak kurar.

    Her FK kenarı (child.fkey -> parent) iki yönlü bağlanır: bilgi
    hem üst tablodan alt tabloya hem alt tablodan üst tabloya akabilir
    (örn. races -> circuits pist bilgisini taşır, drivers -> results ise
    sürücünün yarış geçmişini taşır).
    """
    adjacency: dict[str, set[str]] = defaultdict(set)
    for table_name, table in db.table_dict.items():
        for _, parent_table in table.fkey_col_to_pkey_table.items():
            adjacency[table_name].add(parent_table)
            adjacency[parent_table].add(table_name)
    return adjacency


def bfs_hop_distances(adjacency: dict[str, set[str]], source: str) -> dict[str, int]:
    """`source` tablosundan diğer tüm tablolara min-hop mesafesini BFS ile bulur."""
    distances = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return distances


def candidate_counts_per_hop(
    adjacency: dict[str, set[str]], source: str, max_hop: int
) -> dict[int, int]:
    """Her hop seviyesinde, o hop'ta erişilebilen (yeni ziyaret edilen) tablo sayısını
    ve o tablolardaki toplam örnek (satır) sayısını raporlamak için şema-seviyesi
    tablo isimlerini döndürür.

    Not: Bu şema-seviyesi bir ölçümdür (Karar D4) — gerçek örnek-seviyesi aday patlaması
    (b^k) çok daha büyüktür çünkü her tablo çok satırlıdır. Burada ölçülen, kaç *farklı
    tablonun* her hop derinliğinde erişilebilir olduğudur.
    """
    distances = bfs_hop_distances(adjacency, source)
    hop_to_tables: dict[int, list[str]] = defaultdict(list)
    for table, hop in distances.items():
        if hop <= max_hop:
            hop_to_tables[hop].append(table)
    return hop_to_tables


def instance_level_fanout(db, source_table: str, max_hop: int) -> dict[int, float]:
    """Örnek-seviyesinde ortalama dallanma faktörünü (b^k'nin gerçek tabanı) tahmin eder.

    Her tablo çifti arasındaki FK kenarı için, kaynak taraftaki bir satırın karşı
    tarafta ortalama kaç satıra eriştiğini (fan-out) ölçer, sonra bunu şema-seviyesi
    hop yollarıyla çarparak k-hop'ta beklenen ortalama aday sayısını tahmin eder.
    """
    adjacency = build_schema_graph(db)
    distances = bfs_hop_distances(adjacency, source_table)

    # Her yönlü kenar için ortalama fan-out (parent bir satırın child'da kaç satırı var).
    fanout: dict[tuple[str, str], float] = {}
    for table_name, table in db.table_dict.items():
        for fkey_col, parent_table in table.fkey_col_to_pkey_table.items():
            n_child_rows = len(table.df)
            n_parent_rows = len(db.table_dict[parent_table].df)
            if n_parent_rows == 0:
                continue
            avg_children_per_parent = n_child_rows / n_parent_rows
            fanout[(parent_table, table_name)] = avg_children_per_parent
            if n_child_rows > 0:
                avg_parents_per_child = 1.0  # her FK satırı tam olarak 1 parent'a bağlı
                fanout[(table_name, parent_table)] = avg_parents_per_child

    # BFS ile source'tan her tabloya giden bir yol üstünden kümülatif fan-out çarpımı.
    cumulative: dict[str, float] = {source_table: 1.0}
    queue = deque([source_table])
    visited = {source_table}
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            step_fanout = fanout.get((node, neighbor), 1.0)
            cumulative[neighbor] = cumulative[node] * step_fanout
            queue.append(neighbor)

    hop_to_avg_candidates: dict[int, float] = defaultdict(float)
    for table, hop in distances.items():
        if hop <= max_hop and hop > 0:
            hop_to_avg_candidates[hop] += cumulative.get(table, 0.0)
    return dict(sorted(hop_to_avg_candidates.items()))


def render_report(
    source: str,
    distances: dict[str, int],
    hop_to_tables: dict[int, list[str]],
    fanout_estimate: dict[int, float],
) -> str:
    lines = []
    lines.append(f"# Şema Grafı Hop Dağılımı — kaynak tablo: `{source}`\n")
    lines.append("## Min-hop mesafe tablosu (şema-seviyesi BFS)\n")
    lines.append("| Tablo | Hop |")
    lines.append("|---|---|")
    for table, hop in sorted(distances.items(), key=lambda x: (x[1], x[0])):
        marker = " ⭐" if table == TARGET_TABLE_OF_INTEREST else ""
        lines.append(f"| {table}{marker} | {hop} |")

    circuits_hop = distances.get(TARGET_TABLE_OF_INTEREST)
    lines.append("")
    lines.append(f"**`{TARGET_TABLE_OF_INTEREST}` mesafesi: {circuits_hop} hop**")
    if circuits_hop == 3:
        lines.append("✅ **Tezin ön koşulu doğrulandı: circuits tam olarak 3-hop'ta.**")
    else:
        lines.append(
            f"🚩 **BEKLENMEDİK: circuits {circuits_hop}-hop'ta, plan.md 3-hop bekliyordu.**"
        )

    lines.append("\n## Hop seviyesi başına erişilebilen tablo sayısı (şema-seviyesi)\n")
    lines.append("| Hop | Yeni tablo sayısı | Tablolar |")
    lines.append("|---|---|---|")
    for hop in sorted(hop_to_tables):
        if hop == 0:
            continue
        tables = hop_to_tables[hop]
        lines.append(f"| {hop} | {len(tables)} | {', '.join(sorted(tables))} |")

    lines.append(
        "\n## Örnek-seviyesi ortalama aday sayısı tahmini (kümülatif fan-out, b^k'nin gerçek rakamı)\n"
    )
    lines.append("| Hop (k) | Tahmini ortalama aday düğüm sayısı |")
    lines.append("|---|---|")
    for hop, count in fanout_estimate.items():
        lines.append(f"| {hop} | {count:,.1f} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET_SPEC)
    parser.add_argument("--source", default=ENTITY_TABLE)
    parser.add_argument("--max-hop", type=int, default=4)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "results" / "hop_distribution.md"),
    )
    args = parser.parse_args()

    ds = load_dataset(args.dataset)
    db = ds.get_db()

    adjacency = build_schema_graph(db)
    distances = bfs_hop_distances(adjacency, args.source)
    hop_to_tables = candidate_counts_per_hop(adjacency, args.source, args.max_hop)
    fanout_estimate = instance_level_fanout(db, args.source, args.max_hop)

    report = render_report(args.source, distances, hop_to_tables, fanout_estimate)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"\n[schema_analysis] Rapor yazıldı: {out_path}")


if __name__ == "__main__":
    main()
