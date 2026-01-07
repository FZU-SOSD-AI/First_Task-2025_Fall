from collections.abc import Iterable
import json

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab                  # id -> bytes
        self.byte_to_id = {v: k for k, v in vocab.items()}
        self.merges = merges
        self.special_tokens = sorted(special_tokens or [], key=len, reverse=True)

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        # vocab.json: token(str) -> id(int)
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f)

        vocab = {idx: tok.encode("utf-8") for tok, idx in raw_vocab.items()}

        merges = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                a, b = line.split()
                merges.append((a.encode("utf-8"), b.encode("utf-8")))

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)

        while i < n:
            # 1️⃣ special token（最长优先）
            matched = False
            for tok in self.special_tokens:
                if text.startswith(tok, i):
                    ids.append(self.byte_to_id[tok.encode("utf-8")])
                    i += len(tok)
                    matched = True
                    break
            if matched:
                continue

            # 2️⃣ 普通文本 chunk（直到下一个 special token）
            j = i
            while j < n and not any(text.startswith(tok, j) for tok in self.special_tokens):
                #从 i 开始向右扩展 j，

#只要 j 位置不是任何 special token 的起点，
#就继续扩展；
#一旦遇到 special token，
#立刻停下。

                j += 1

            chunk = text[i:j]

            # 3️⃣ 拆 symbols（关键：\n 强制单独 token）
            symbols: list[bytes] = []
            for ch in chunk:
                if ch == "\n":
                    symbols.append(b"\n")
                else:
                    symbols.extend(bytes([b]) for b in ch.encode("utf-8"))

            # 4️⃣ 对「非换行」段做 BPE merge
            merged: list[bytes] = []
            run: list[bytes] = []

            def merge_run(run_symbols: list[bytes]) -> list[bytes]:
                out = run_symbols
                for a, b in self.merges:
                    k = 0
                    new = []
                    while k < len(out):
                        if k + 1 < len(out) and out[k] == a and out[k + 1] == b:
                            new.append(a + b)
                            k += 2
                        else:
                            new.append(out[k])
                            k += 1
                    out = new
                return out

            for s in symbols + [None]:
                if s == b"\n" or s is None:
                    if run:
                        merged.extend(merge_run(run))
                        run = []
                    if s == b"\n":
                        merged.append(b"\n")
                else:
                    run.append(s)

            # 5️⃣ 转 token id
            for s in merged:
                ids.append(self.byte_to_id[s])

            i = j

        return ids

    def encode_iterable(self, iterable: Iterable[str]):
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")
