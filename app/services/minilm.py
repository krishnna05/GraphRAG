"""CPU-only MiniLM with attention-mask mean pooling."""
from functools import lru_cache

import numpy as np

from app.ingestion.chunker import Chunk, split_document
from app.services.embeddings import Space

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 256


class MiniLM:
    space = Space.MINILM

    def __init__(self):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        def asset(filename):
            return hf_hub_download(self.space.model, filename, revision=REVISION, token=False)

        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            asset("onnx/model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def split(self, name: str, text: str) -> list[Chunk]:
        # Preserve original character offsets. Shrink windows until every passage fits.
        size = 1200
        while size >= 1:
            chunks = split_document(name, text, size, size // 7)
            if all(len(self.tokenizer.encode(c.text).ids) <= MAX_TOKENS for c in chunks):
                return chunks
            size //= 2
        raise ValueError("Unable to fit document into MiniLM windows.")

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch(texts[start:start + 16])
            width = max(len(item.ids) for item in batch)
            if width > MAX_TOKENS:
                raise ValueError("MiniLM input exceeds 256 tokens. Shorten the question.")
            ids = np.zeros((len(batch), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, item in enumerate(batch):
                ids[i, :len(item.ids)] = item.ids
                mask[i, :len(item.ids)] = 1
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self.session.run(None, inputs)[0]
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if pooled.shape != (len(batch), self.space.dimensions) or not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("Invalid MiniLM output.")
            vectors.extend((pooled / norms).tolist())
        return vectors


@lru_cache(maxsize=1)
def load_minilm() -> MiniLM:
    return MiniLM()
