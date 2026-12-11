"""The text-classification stream (the continual-learning benchmark of Zhang et al. 2015, as used by
LFPT5 and O-LoRA) as label-word tasks for causal language models.

Every label word is a single token in the Pythia (GPT-NeoX) tokenizer, so scoring uses one forward
pass and has no length bias. Examples are sampled class-balanced from each dataset's *training* split
with a fixed seed; validation examples come from the same split and never overlap the training
ones. The test splits are not touched here.
"""
from __future__ import annotations

import random

from .tasks import TaskSpec

# name -> (hub id, text builder, label field, task spec)
TASKS: dict[str, tuple] = {
    "ag": ("fancyzhx/ag_news", lambda r: r["text"], "label",
           TaskSpec("ag", "News: {text}\nTopic:", ("World", "Sports", "Business", "Technology"))),
    "dbpedia": ("fancyzhx/dbpedia_14", lambda r: f'{r["title"]}. {r["content"].strip()}', "label",
                TaskSpec("dbpedia", "Article: {text}\nCategory:",
                         ("Company", "School", "Artist", "Player", "Official", "Vehicle", "Building",
                          "Nature", "Village", "Animal", "Plant", "Album", "Film", "Book"))),
    "yahoo": ("community-datasets/yahoo_answers_topics",
              lambda r: f'{r["question_title"]} {r["question_content"]} {r["best_answer"]}'.strip(), "topic",
              TaskSpec("yahoo", "Question: {text}\nTopic:",
                       ("Society", "Science", "Health", "Education", "Computer", "Sports", "Business",
                        "Entertainment", "Family", "Politics"))),
    "amazon": ("SetFit/amazon_reviews_multi_en", lambda r: r["text"], "label",
               TaskSpec("amazon", "Review: {text}\nRating:", ("terrible", "bad", "okay", "good", "great"))),
}

# The three standard orders (O-LoRA, Table 7).
ORDERS = {
    "O1": ("dbpedia", "amazon", "yahoo", "ag"),
    "O2": ("dbpedia", "amazon", "ag", "yahoo"),
    "O3": ("yahoo", "amazon", "ag", "dbpedia"),
}


def balanced_split(labels: list[int], n_classes: int, n_train: int, n_val_per_class: int, seed: int):
    """Disjoint class-balanced index sets (train, val) drawn from ``labels``.

    Train gets ``n_train // n_classes`` per class (the remainder goes to the first classes);
    val gets ``n_val_per_class`` per class. Raises if a class has too few examples.
    """
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {c: [] for c in range(n_classes)}
    for i, y in enumerate(labels):
        by_class[int(y)].append(i)
    base, extra = divmod(n_train, n_classes)
    train, val = [], []
    for c in range(n_classes):
        idx = by_class[c]
        rng.shuffle(idx)
        k = base + (1 if c < extra else 0)
        if len(idx) < k + n_val_per_class:
            raise ValueError(f"class {c} has {len(idx)} examples, needs {k + n_val_per_class}")
        train += idx[:k]
        val += idx[k:k + n_val_per_class]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def load_task(name: str, n_train: int, n_val_per_class: int, seed: int = 0):
    """(spec, (train_texts, train_ys), (val_texts, val_ys)) from the training split of ``name``."""
    from datasets import load_dataset

    hub, text_of, label_field, spec = TASKS[name]
    ds = load_dataset(hub, split="train")
    labels = ds[label_field]
    tr, va = balanced_split(labels, len(spec.labels), n_train, n_val_per_class, seed)

    def take(idx):
        rows = ds.select(idx)
        return [text_of(r) for r in rows], [int(r[label_field]) for r in rows]

    return spec, take(tr), take(va)
