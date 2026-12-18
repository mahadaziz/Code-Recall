"""The embedding model on a few hand-written functions.

Skips if the pinned model isn't downloaded, so these tests never trigger a download.
"""

import numpy as np
import pytest
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from code_recall import embed

try:
    snapshot_download(
        embed.MODEL, revision=embed.REVISION, ignore_patterns=["*.py"], local_files_only=True
    )
except LocalEntryNotFoundError:
    pytest.skip("embedding model not downloaded", allow_module_level=True)

# Each question with the one function that answers it. The questions avoid the
# functions' own words where they can, so matching words alone wouldn't do it.
PAIRS = [
    (
        "read settings from a file on disk",
        "def load_config(path):\n    with open(path) as f:\n        return json.load(f)\n",
    ),
    (
        "check whether the login secret someone typed is right",
        (
            "def verify_password(user, password):\n"
            "    return hmac.compare_digest(hash_password(password), user.password_hash)\n"
        ),
    ),
    (
        "email everyone on a list",
        (
            "def notify(recipients, body):\n"
            "    smtp = smtplib.SMTP('localhost')\n"
            "    for r in recipients:\n"
            "        smtp.sendmail('noreply@example.com', r, body)\n"
        ),
    ),
    (
        "average of some numbers",
        "def mean(values):\n    return sum(values) / len(values)\n",
    ),
    (
        "shrink a picture to a small preview",
        "def make_thumbnail(image, size=(128, 128)):\n    return image.resize(size)\n",
    ),
]


@pytest.fixture(scope="module")
def model():
    return embed.load_model()


def test_vectors_have_768_numbers_and_length_1(model):
    vectors = embed.embed_code(model, [code for _, code in PAIRS])
    assert vectors.shape == (len(PAIRS), embed.DIMENSIONS)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    query = embed.embed_query(model, "average of some numbers")
    assert query.shape == (embed.DIMENSIONS,)


def test_each_question_ranks_its_own_function_first(model):
    code_vectors = embed.embed_code(model, [code for _, code in PAIRS])
    for i, (question, _) in enumerate(PAIRS):
        # Both are scaled to length 1, so the dot product is the cosine similarity.
        similarities = code_vectors @ embed.embed_query(model, question)
        assert similarities.argmax() == i, (question, similarities.round(3))


def test_the_embedded_text_names_the_file_and_function_first():
    text = embed.code_text("src/flask/blueprints.py", "Blueprint.register", "    def register(")
    assert text == "# src/flask/blueprints.py Blueprint.register\n    def register("
    # Braces in code are left alone.
    assert embed.code_text("a.py", "f", "x = {}") == "# a.py f\nx = {}"


def test_long_code_is_cut_at_max_tokens(model):
    long_code = "def f():\n" + "    x = 1\n" * 3000
    tokens = model.tokenize([long_code])["input_ids"]
    assert tokens.shape[1] == embed.MAX_TOKENS
