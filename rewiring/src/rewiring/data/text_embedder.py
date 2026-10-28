# Kaynak (birebir kopyalandı, Karar D1): snap-stanford/relbench examples/text_embedder.py
# https://github.com/snap-stanford/relbench/blob/main/examples/text_embedder.py
#
# Faz 6 (2026-09-02): opsiyonel `out_dim` eklendi. rel-stack (4.2M satır, metin-
# ağır tablolar -- postHistory.Text 1.17M satır, posts.Body 334K satır vb.)
# üzerinde koşarken makine RAM'i tükenip donuyordu (kullanıcı gözlemi: "gece
# boyu bilgisayar dondu, RAM %100'deydi"). Kök neden: GloVe 300d gömme, HER
# metin sütunu × HER satır için 300×4=1200 bayt tutuyor -- rel-stack'in metin-
# ağır tablolarında yalnızca gömme tensörleri ~13 GB'a çıkıyor (16 GB'lık
# makinede, diğer uygulamalarla birlikte, pratik olarak imkansız). `out_dim`
# verilirse 300d çıktı, blok-ortalaması ile (300/out_dim'lik bloklar) aşağı
# örneklenir -- rastgele kesme (ilk N boyut) değil, TÜM boyutların bilgisini
# korur. rel-f1 (zaten tamamlandı, yeniden koşulmuyor) etkilenmiyor.
from typing import List, Optional

import torch

# Please run `pip install -U sentence-transformers`
from sentence_transformers import SentenceTransformer
from torch import Tensor


class GloveTextEmbedding:
    def __init__(self, device: Optional[torch.device] = None, out_dim: Optional[int] = None):
        self.model = SentenceTransformer(
            "sentence-transformers/average_word_embeddings_glove.6B.300d",
            device=device,
        )
        self.out_dim = out_dim

    def __call__(self, sentences: List[str]) -> Tensor:
        # Some RelBench datasets can contain missing values in text columns.
        # SentenceTransformers tokenizers expect strings.
        cleaned: List[str] = []
        for s in sentences:
            if s is None:
                cleaned.append("")
            elif isinstance(s, str):
                cleaned.append(s)
            else:
                # Handle NaN/float/other scalars.
                try:
                    if isinstance(s, float) and s != s:  # NaN
                        cleaned.append("")
                    else:
                        cleaned.append(str(s))
                except Exception:
                    cleaned.append("")
        emb = self.model.encode(cleaned, convert_to_tensor=True)
        if self.out_dim is not None and self.out_dim < emb.shape[1]:
            n, d = emb.shape
            assert d % self.out_dim == 0, f"{d} boyutu {self.out_dim}'e tam bolunmuyor"
            emb = emb.view(n, self.out_dim, d // self.out_dim).mean(dim=2)
        return emb
