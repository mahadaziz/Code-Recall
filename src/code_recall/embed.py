"""Turn code and questions into vectors with nomic-ai/CodeRankEmbed.

The model reads a piece of text and returns 768 numbers. Texts with similar
meaning get nearby vectors, so a question can find a function that shares no
words with it.

The model is pinned to one revision. Its model card loads it with
trust_remote_code=True, which runs Python files downloaded with the model. We
don't: transformers has its own copy of the same architecture (NomicBert), and
load_model() skips the model's Python files when downloading. Every weight in
the file loads into that class with none missing or left over.

Each function is embedded with a comment line in front naming its file and
qualified name, so a method's vector knows its class: the text of
Blueprint.register never says "Blueprint" otherwise.

Load the model once with load_model(), then embed many texts with it.

    uv run python -m code_recall.embed   # embed every stored function that has no vector yet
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
# Questions get this instruction in front, as the model was trained. Code gets
# no instruction, only the comment line from TEXT_FORMAT.
QUERY_PREFIX = "Represent this query for searching relevant code: "
# What is embedded for each function. If you change it, drop the vectors table.
TEXT_FORMAT = "# {path} {qualname}\n{source}"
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


def code_text(path: str, qualname: str, source: str) -> str:
    """The text embedded for one function: a comment line naming it, then its source.

    >>> code_text("src/flask/blueprints.py", "Blueprint.register", "    def register(...")
    '# src/flask/blueprints.py Blueprint.register\\n    def register(...'
    """
    return TEXT_FORMAT.format(path=path, qualname=qualname, source=source)


def embed_code(model: SentenceTransformer, texts: list[str], batch_size: int = 8) -> ndarray:
    """One vector per text from code_text(), scaled to length 1, in the order given."""
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True)


def embed_query(model: SentenceTransformer, query: str) -> ndarray:
    """The question's vector, scaled to length 1."""
    return model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]


def embed_missing(conn: psycopg.Connection, model: SentenceTransformer, group: int = 64) -> int:
    """Embed every stored function that has no vector from REVISION yet, and store the vectors.

    A function needs its own vector when its body, path or qualified name differs,
    because all three are in the embedded text. Shortest first, so each batch holds
    code of similar length and little time is spent on padding. Each group is saved
    as soon as it's done, so stopping part-way loses at most one group. Returns how
    many texts were embedded.
    """
    missing = store.functions_without_vector(conn, REVISION)
    texts = [code_text(path, qualname, source) for _, path, qualname, source in missing]
    order = sorted(range(len(missing)), key=lambda i: len(texts[i]))
    start = time.perf_counter()
    for first in range(0, len(order), group):
        chosen = order[first : first + group]
        vectors = embed_code(model, [texts[i] for i in chosen])
        keys = [missing[i][:3] for i in chosen]  # (body hash, path, qualname)
        store.save_vectors(conn, REVISION, keys, vectors)
        minutes = (time.perf_counter() - start) / 60
        done = first + len(chosen)
        print(f"{done} of {len(missing)} functions embedded, {minutes:.1f} min", file=sys.stderr)
    return len(missing)


def main() -> None:
    conn = store.connect()
    model = load_model()
    start = time.perf_counter()
    count = embed_missing(conn, model)
    minutes = (time.perf_counter() - start) / 60
    print(f"embedded {count} functions in {minutes:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
