"""Turn code and questions into vectors with nomic-ai/CodeRankEmbed.

The model reads a piece of text and returns 768 numbers. Texts with similar
meaning get nearby vectors, so a question can find a function that shares no
words with it.

The model is pinned to one revision. Its model card loads it with
trust_remote_code=True, which runs Python files downloaded with the model. We
don't: transformers has its own copy of the same architecture (NomicBert), and
load_model() skips the model's Python files when downloading. Every weight in
the file loads into that class with none missing or left over.

Load the model once with load_model(), then embed many texts with it.

    uv run python -m code_recall.embed   # embed every stored body that has no vector yet
"""

import sys
import time

import psycopg
from huggingface_hub import snapshot_download
from numpy import ndarray
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

from code_recall import store

MODEL = "nomic-ai/CodeRankEmbed"
REVISION = "3c4b60807d71f79b43f3c4363786d9493691f8b1"
# Questions get this prefix and code gets none, as the model was trained.
QUERY_PREFIX = "Represent this query for searching relevant code: "
DIMENSIONS = 768
# The model was trained on texts of up to 2048 tokens, and transformers' NomicBert
# allows no more. Longer code is cut off at the end.
MAX_TOKENS = 2048


def load_model() -> SentenceTransformer:
    """Download the pinned revision once (it is cached afterwards) and load it.

    The model is built from its two parts rather than from the repo's own
    sentence-transformers settings, which pass an option NomicBert doesn't take.
    The parts: the transformer, then CLS pooling (the vector of the first token
    stands for the whole text), as in the model's 1_Pooling/config.json.
    """
    path = snapshot_download(MODEL, revision=REVISION, ignore_patterns=["*.py"])
    transformer = Transformer(path, max_seq_length=MAX_TOKENS)
    pooling = Pooling(DIMENSIONS, "cls")
    return SentenceTransformer(modules=[transformer, pooling], device="cpu")


def embed_code(model: SentenceTransformer, sources: list[str], batch_size: int = 8) -> ndarray:
    """One vector per function source, scaled to length 1, in the order given."""
    return model.encode(sources, batch_size=batch_size, normalize_embeddings=True)


def embed_query(model: SentenceTransformer, query: str) -> ndarray:
    """The question's vector, scaled to length 1."""
    return model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]


def embed_missing(conn: psycopg.Connection, model: SentenceTransformer, group: int = 64) -> int:
    """Embed every stored body that has no vector from REVISION yet, and store the vectors.

    Shortest bodies go first, so each batch holds code of similar length and little
    time is spent on padding. Each group of bodies is saved as soon as it's done, so
    stopping part-way loses at most one group. Returns how many bodies were embedded.
    """
    missing = store.bodies_without_vector(conn, REVISION)
    missing.sort(key=lambda row: len(row[1]))
    start = time.perf_counter()
    for i in range(0, len(missing), group):
        rows = missing[i : i + group]
        vectors = embed_code(model, [source for _, source in rows])
        store.save_vectors(conn, REVISION, [h for h, _ in rows], vectors)
        minutes = (time.perf_counter() - start) / 60
        print(
            f"{i + len(rows)} of {len(missing)} bodies embedded, {minutes:.1f} min", file=sys.stderr
        )
    return len(missing)


def main() -> None:
    conn = store.connect()
    model = load_model()
    start = time.perf_counter()
    count = embed_missing(conn, model)
    minutes = (time.perf_counter() - start) / 60
    print(f"embedded {count} bodies in {minutes:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
