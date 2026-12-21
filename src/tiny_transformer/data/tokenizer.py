from tokenizers import Tokenizer  # hugging face library for BPE tokenization


class SubwordTokenizer:
    def __init__(self, model_id: str = "Qwen/Qwen3-0.6B"):
        # loads the pretrained tokenizer vocab
        self.tokenizer = Tokenizer.from_pretrained(model_id).compile()

        # total numbers of unique tokens in vocab
        self.vocab_size = self.compiled.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        # text to list of int token Ids
        return self.compiled.encode(text).ids

    def decode(self, token_ids: list[int]) -> str:
        # list of int token Ids to text
        return self.compiled.decode(token_ids)
