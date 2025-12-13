import regex as re
from typing import List, Dict, Tuple, Optional, Iterable, Iterator
import json

# GPT-2正则表达式
PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


class Tokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]],
                 special_tokens: Optional[List[str]] = None):
        self.vocab = vocab
        # 创建反向词表: bytes -> id
        self.token_to_id = {v: k for k, v in vocab.items()}
        # 比如(b'a',b'b')
        self.merges = merges
        # 列表索引越小，优先级就会越高
        self.merges_rank = {pair: i for i, pair in enumerate(merges)}

        self.special_tokens = special_tokens if special_tokens else []
        # 创建特殊 Token 到 ID 的映射
        self.special_token_to_id = {}
        for st in self.special_tokens:
            st_bytes = st.encode("utf-8")
            if st_bytes in self.token_to_id:
                self.special_token_to_id[st] = self.token_to_id[st_bytes]

        # 预编译特殊Token的切分正则
        if self.special_tokens:
            # 按长度降序排列特殊Token
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            self.special_pattern = re.compile(
                "(" + "|".join(re.escape(k) for k in sorted_specials) + ")"
            )
        else:
            self.special_pattern = None

    # 进行合并，读取merges规则用于encode的处理
    def _bpe_merge(self, token_bytes: bytes) -> List[int]:
        # 一开始每个字节都是一个单独的 token
        # list of bytes objects
        # 拿到单独的ASCII，比如[[104],[105]]
        # 最后是[b'h',b'i']
        word = [bytes([b]) for b in token_bytes]

        while len(word) > 1:
            # 获取当前所有的相邻pair
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]

            # 找到在 merges 中排名最靠前的pair
            # 如果所有 pair 都不在 merges 中，则 min_pair 为 None
            min_rank = float('inf')
            min_pair = None

            for pair in pairs:
                # get:查到就返回i，查不到就无穷大
                rank = self.merges_rank.get(pair, float('inf'))
                if rank < min_rank:
                    min_rank = rank
                    min_pair = pair

            # 如果没有可以合并的 pair，结束
            if min_pair is None:
                break

            # 执行合并
            p0, p1 = min_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == p0 and word[i + 1] == p1:
                    new_word.append(p0 + p1)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        # 将最终的 bytes 列表转换为 ID
        return [self.token_to_id[w] for w in word]

    def encode(self, text: str) -> List[int]:
        ids = []

        # 第一层切分：特殊 Token
        if self.special_pattern:
            parts = self.special_pattern.split(text)
        else:
            parts = [text]

        # 过滤空字符串(re.split 可能产生空串)
        parts = [p for p in parts if p]

        for part in parts:
            # 如果是特殊Token，直接转 ID
            if part in self.special_token_to_id:
                ids.append(self.special_token_to_id[part])
            else:
                # 如果是普通文本，进行单词切分
                words = PAT.findall(part)
                for word_text in words:
                    # 转为 bytes
                    word_bytes = word_text.encode("utf-8")
                    # 执行 BPE 合并并获取 ID
                    word_ids = self._bpe_merge(word_bytes)
                    ids.extend(word_ids)

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        流式编码函数。
        输入是一个可迭代对象（比如文件句柄，每次读一行），
        输出是一个生成器，逐个 yield token ID。
        这样处理几个 GB 的文件时，内存占用依然很低。
        """
        for text_chunk in iterable:
            # 对每一块文本进行编码
            token_ids = self.encode(text_chunk)
            # 逐个产出 ID
            for token_id in token_ids:
                yield token_id

    def decode(self, ids: List[int]) -> str:
        # ID -> Bytes
        byte_parts = []
        for i in ids:
            if i in self.vocab:
                byte_parts.append(self.vocab[i])

        # 拼接bytes
        full_bytes = b"".join(byte_parts)

        # 解码为字符串，“必须使用 errors='replace'，这会自动将任何无效的字节序列替换为 Unicode 替换字符 (U+FFFD)。”
        return full_bytes.decode("utf-8", errors="replace")


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        pass