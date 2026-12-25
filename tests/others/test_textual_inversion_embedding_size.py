import torch
from torch import nn

from diffusers.loaders.textual_inversion import TextualInversionLoaderMixin


class DummyTokenizer:
    def __init__(self):
        self.vocab = {"hello": 0}
        self.added_tokens_encoder = {}

    def get_vocab(self):
        return {**self.vocab, **self.added_tokens_encoder}

    def add_tokens(self, token):
        self.added_tokens_encoder[token] = len(self.get_vocab())

    def convert_tokens_to_ids(self, token):
        return self.get_vocab()[token]

    def __len__(self):
        return len(self.get_vocab())


class DummyTextEncoder:
    def __init__(self, dim):
        self._embeddings = nn.Embedding(2, dim)
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def get_input_embeddings(self):
        return self._embeddings

    def resize_token_embeddings(self, new_num_tokens):
        self._embeddings = nn.Embedding(new_num_tokens, self._embeddings.embedding_dim)


class DummyPipeline(TextualInversionLoaderMixin):
    def __init__(self):
        self.hf_device_map = None
        self.components = {}


def test_load_textual_inversion_resizes_embedding_to_text_encoder_dim():
    # Regression test for #10373: SD 1.5 textual inversions have 768 dimensions,
    # while SD 2.1 text encodings use 1024 dimensions.
    pipe = DummyPipeline()
    tokenizer = DummyTokenizer()
    text_encoder = DummyTextEncoder(dim=32)
    embedding = torch.linspace(-1, 1, 16)

    pipe.load_textual_inversion(
        {"<concept>": embedding.unsqueeze(0)},
        token="<concept>",
        tokenizer=tokenizer,
        text_encoder=text_encoder,
    )

    token_id = tokenizer.convert_tokens_to_ids("<concept>")
    loaded = text_encoder.get_input_embeddings().weight[token_id]
    assert loaded.shape == (32,)
