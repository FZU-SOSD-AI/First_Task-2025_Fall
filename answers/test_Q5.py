from __future__ import annotations
import pickle
from typing import Dict, List, Optional, Tuple, Iterable, Iterator


class Tokenizer:
    def __init__(
        self,
        vocab: Dict[bytes, int],
        merges: List[Tuple[bytes, bytes]],
        special_tokens: Optional[List[str]] = None
    ):
        self.vocab = vocab  # {token_bytes: token_id}
        self.merges = merges  # [(pair1, pair2), ...]
        self.special_tokens = special_tokens or []
        self.inv_vocab = {v: k for k, v in vocab.items()}  # {token_id: token_bytes}
        # 构建 merge rank 方便查找
        self.merge_ranks = {pair: i for i, pair in enumerate(merges)}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: Optional[List[str]] = None
    ) -> Tokenizer:
        # 加载 vocab.pkl（格式：{token_id: token_bytes}）
        with open(vocab_filepath, "rb") as f:
            id2token = pickle.load(f)
        vocab = {v: k for k, v in id2token.items()}  # 转为 {token_bytes: token_id}

        # 加载 merges.pkl（格式：List[Tuple[bytes, bytes]]）
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    def _bpe(self, token_bytes: bytes) -> List[bytes]:
        # 初始分词：每个 byte 一个 token
        tokens = [bytes([b]) for b in token_bytes]
        if len(tokens) == 1:
            return tokens

        while True:
            # 找所有相邻 pair
            pairs = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
            if not pairs:
                break

            # 找最优 pair（merge_ranks 中 rank 最小）
            best_pair = None
            best_rank = float("inf")
            for p in pairs:
                if p in self.merge_ranks and self.merge_ranks[p] < best_rank:
                    best_pair = p
                    best_rank = self.merge_ranks[p]

            if best_pair is None:
                break

            # 合并 best_pair
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens)-1 and (tokens[i], tokens[i+1]) == best_pair:
                    new_tokens.append(tokens[i] + tokens[i+1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return tokens

    def encode(self, text: str) -> List[int]:
        text_bytes = text.encode("utf-8")
        bpe_tokens = self._bpe(text_bytes)
        ids = []
        for t in bpe_tokens:
            if t in self.vocab:
                ids.append(self.vocab[t])
            else:
                # 处理未在 vocab 中的 token，使用第一个特殊 token
                if self.special_tokens:
                    ids.append(self.vocab[self.special_tokens[0].encode("utf-8")])
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            for id_ in self.encode(text):
                yield id_  # 流式生成 token id

    def decode(self, ids: List[int]) -> str:
        byte_seq = b"".join([self.inv_vocab[i] for i in ids])
        return byte_seq.decode("utf-8", errors="replace")


# ------------------------------
# 测试代码（匹配 tests 目录下的 bpe_output）
# ------------------------------
def test_tokenizer():
    # 路径改为 tests 目录下的 bpe_output
    vocab_path = "bpe_output/bpe_output/vocab.pkl"
    merges_path = "bpe_output/bpe_output/merges.pkl"
    special_tokens = ["<<<<|endoftext|>"]

    # 初始化 Tokenizer
    tokenizer = Tokenizer.from_files(vocab_path, merges_path, special_tokens)

    # 测试编码
    test_text = "Hello, BPE Tokenizer!"
    token_ids = tokenizer.encode(test_text)
    print(f"原始文本：{test_text}")
    print(f"编码后的 token id：{token_ids}")

    # 测试解码
    decoded_text = tokenizer.decode(token_ids)
    print(f"解码后的文本：{decoded_text}")

    # 测试流式编码
    text_iter = ["Test sentence 1", "Test sentence 2"]
    stream_ids = list(tokenizer.encode_iterable(text_iter))
    print(f"流式编码结果：{stream_ids}")


if __name__ == "__main__":
    test_tokenizer()