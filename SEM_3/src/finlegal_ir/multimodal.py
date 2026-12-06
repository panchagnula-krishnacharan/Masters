"""CLIP page-image retrieval and text+image fusion for Phase 5."""
from __future__ import annotations

import numpy as np

CLIP_NAME = "openai/clip-vit-base-patch32"


class ClipIndex:
    def __init__(self, image_emb: np.ndarray, doc_ids: list[str]):
        self.emb = image_emb.astype(np.float32)
        self.doc_ids = doc_ids

    @classmethod
    def encode_images(
        cls, paths: list[str], batch_size: int = 16, show_progress: bool = True
    ) -> np.ndarray:
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(CLIP_NAME).eval()
        proc = CLIPProcessor.from_pretrained(CLIP_NAME)
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(paths), batch_size):
                imgs = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
                inputs = proc(images=imgs, return_tensors="pt")
                feats = model.get_image_features(**inputs)
                if hasattr(feats, "pooler_output"):
                    feats = feats.pooler_output
                out.append(feats.numpy())
                if show_progress:
                    done = min(start + batch_size, len(paths))
                    print(f"  clip {done}/{len(paths)}", flush=True)
        return np.vstack(out)

    @classmethod
    def encode_text(cls, queries: list[str]) -> np.ndarray:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(CLIP_NAME).eval()
        proc = CLIPProcessor.from_pretrained(CLIP_NAME)
        with torch.no_grad():
            inputs = proc(text=queries, return_tensors="pt", padding=True, truncation=True)
            feats = model.get_text_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            return feats.numpy()

    def search(self, text_emb: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        e = self.emb / (np.linalg.norm(self.emb, axis=1, keepdims=True) + 1e-9)
        q = text_emb.reshape(-1)
        q = q / (np.linalg.norm(q) + 1e-9)
        scores = e @ q
        idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in idx]

    def save(self, path: str) -> None:
        np.savez_compressed(path, emb=self.emb, doc_ids=np.array(self.doc_ids))

    @classmethod
    def load(cls, path: str) -> "ClipIndex":
        z = np.load(path, allow_pickle=True)
        return cls(z["emb"], list(z["doc_ids"]))


def late_fuse(
    text_scores: dict[int, float], image_scores: dict[int, float], alpha: float, top_k: int = 10
) -> list[tuple[int, float]]:
    """alpha weights normalized text score; 1-alpha weights image score."""
    def norm(scores: dict[int, float]) -> dict[int, float]:
        if not scores:
            return {}
        vals = np.array(list(scores.values()))
        lo, hi = vals.min(), vals.max()
        span = hi - lo or 1.0
        return {k: (v - lo) / span for k, v in scores.items()}

    t, i = norm(text_scores), norm(image_scores)
    fused = {d: alpha * t.get(d, 0.0) + (1 - alpha) * i.get(d, 0.0) for d in set(t) | set(i)}
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_k]
