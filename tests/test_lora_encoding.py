"""The tokenisation of a training example, tested without torch.

This is the part of the real training path that cannot be exercised on a machine
without a GPU and is also the part most likely to be silently wrong: if the
prompt is not masked correctly, the model learns to reproduce instructions and
the whole experiment measures nothing.  So it is tested against a stub tokenizer
that behaves like a real one in the two respects that matter -- it splits text
into tokens and it has an ``eos_token``.
"""

from __future__ import annotations

import pytest

from cooperative_distillation.training.base import TrainingConfig
from cooperative_distillation.training.lora_peft import PROMPT_TEMPLATE, LoraTrainer


class StubTokenizer:
    """Word-level tokenizer: one token per whitespace-separated word."""

    eos_token = "</s>"
    chat_template = None
    pad_token = "<pad>"
    pad_token_id = 0

    def __init__(self) -> None:
        self.vocab: dict = {}

    def __call__(self, text, add_special_tokens=True):
        ids = []
        for word in str(text).split():
            ids.append(self.vocab.setdefault(word, len(self.vocab) + 1))
        return {"input_ids": ids}


class ChatStubTokenizer(StubTokenizer):
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True):
        return "<|user|> %s <|assistant|>" % messages[0]["content"]


def trainer() -> LoraTrainer:
    return LoraTrainer("unused", "unused")


ROW = {"example_id": "E1",
       "instruction": "Fix the exception handling in the function below.",
       "input": "def f ( s ) : return int ( s )",
       "output": "def f ( s ) : try : return int ( s ) except ValueError : return 0"}


def test_only_the_answer_contributes_to_the_loss():
    tok = StubTokenizer()
    item = trainer()._encode(tok, ROW, 512)
    assert item is not None
    masked = [i for i, label in enumerate(item["labels"]) if label == -100]
    unmasked = [i for i, label in enumerate(item["labels"]) if label != -100]
    assert len(masked) == item["prompt_tokens"]
    assert len(unmasked) == item["answer_tokens"]
    # the unmasked labels are exactly the answer tokens, in order
    assert [item["labels"][i] for i in unmasked] == \
        item["input_ids"][item["prompt_tokens"]:]
    assert masked == list(range(item["prompt_tokens"]))


def test_lengths_line_up_everywhere():
    item = trainer()._encode(StubTokenizer(), ROW, 512)
    assert len(item["input_ids"]) == len(item["labels"]) == len(item["attention_mask"])
    assert set(item["attention_mask"]) == {1}


def test_a_long_prompt_is_truncated_from_the_left_and_the_answer_survives():
    tok = StubTokenizer()
    row = dict(ROW, input=" ".join("filler%d" % i for i in range(4000)))
    item = trainer()._encode(tok, row, 64)
    assert item is not None
    assert len(item["input_ids"]) == 64
    # the answer is intact and still the only unmasked part
    assert item["answer_tokens"] > 0
    assert item["prompt_tokens"] == 64 - item["answer_tokens"]
    assert any(label != -100 for label in item["labels"])
    full = trainer()._encode(tok, ROW, 512)
    assert item["input_ids"][-item["answer_tokens"]:] == \
        full["input_ids"][-full["answer_tokens"]:]


def test_an_answer_that_cannot_fit_is_dropped_not_truncated():
    tok = StubTokenizer()
    row = dict(ROW, output=" ".join("token%d" % i for i in range(500)))
    assert trainer()._encode(tok, row, 64) is None


def test_no_encoding_is_ever_fully_masked():
    tok = StubTokenizer()
    for limit in (16, 24, 40, 64, 128, 512):
        item = trainer()._encode(tok, ROW, limit)
        if item is None:
            continue
        assert any(label != -100 for label in item["labels"]), limit


def test_a_chat_template_is_used_when_the_tokenizer_has_one():
    plain = trainer()._encode(StubTokenizer(), ROW, 512)
    chat = trainer()._encode(ChatStubTokenizer(), ROW, 512)
    assert chat["prompt_tokens"] != plain["prompt_tokens"]
    assert chat["answer_tokens"] == plain["answer_tokens"]


def test_the_chat_template_can_be_switched_off():
    plain_trainer = LoraTrainer("unused", "unused", chat_template=False)
    item = plain_trainer._encode(ChatStubTokenizer(), ROW, 512)
    reference = trainer()._encode(StubTokenizer(), ROW, 512)
    assert item["prompt_tokens"] == reference["prompt_tokens"]


def test_the_prompt_template_mentions_both_fields():
    rendered = PROMPT_TEMPLATE.format(instruction="I", input="X")
    assert "I" in rendered and "X" in rendered


def test_training_refuses_an_empty_dataset():
    with pytest.raises((ValueError, RuntimeError)):
        trainer().train([], TrainingConfig(), adapter_id="x")


def test_the_missing_dependency_message_names_what_to_install():
    try:
        import torch  # noqa: F401
        pytest.skip("torch is installed here, so the guidance path is not taken")
    except ImportError:
        pass
    with pytest.raises(RuntimeError) as caught:
        trainer().train([dict(ROW)], TrainingConfig(), adapter_id="x")
    message = str(caught.value)
    for expected in ("torch", "peft", "accelerate", "simulated"):
        assert expected in message
