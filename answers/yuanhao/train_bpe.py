import regex as re
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Tuple, Dict

# GPT-2 regex
GPT2_PATTERN = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
token_re = re.compile(GPT2_PATTERN)

def _split_specials(text: str, specials: List[str]) -> List[str]:
    if not specials:
        return [text]
    esc = [re.escape(s) for s in specials]
    regex_split = re.compile("(" + "|".join(esc) + ")")
    parts = regex_split.split(text)
    return [p for p in parts if p != ""]

def _pretokenize(segment: str, specials_set: set) -> List[Tuple[bytes, ...]]:
    if segment in specials_set:
        return [(segment.encode("utf-8"),)]
    tokens_out = []
    for m in token_re.finditer(segment):
        tok = m.group(0)
        if not tok:
            continue
        bseq = tok.encode("utf-8")
        symbols = tuple(bytes([b]) for b in bseq)
        if symbols:
            tokens_out.append(symbols)
    return tokens_out

def train_bpe(input_path: str, vocab_size: int, special_tokens: List[str]):
    pth = Path(input_path)
    if not pth.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")
    text = pth.read_text(encoding="utf-8")

    chunks = _split_specials(text, special_tokens)
    specials_set = set(special_tokens)

    word_counter: Counter = Counter()
    for chunk in chunks:
        tokens = _pretokenize(chunk, specials_set)
        for t in tokens:
            word_counter[t] += 1

    # 初始化 vocab
    vocab_list: List[bytes] = [s.encode("utf-8") for s in special_tokens] + [bytes([i]) for i in range(256)]
    merges: List[Tuple[bytes, bytes]] = []

    words: List[List[bytes]] = [list(w) for w in word_counter.keys()]
    freqs: List[int] = list(word_counter.values())

    pair_counts: Dict[Tuple[bytes, bytes], int] = defaultdict(int)
    pair_to_word_idx: Dict[Tuple[bytes, bytes], set] = defaultdict(set)

    for idx, (w, f) in enumerate(zip(words, freqs)):
        for i in range(len(w) - 1):
            pair = (w[i], w[i + 1])
            pair_counts[pair] += f
            pair_to_word_idx[pair].add(idx)

    current_vocab_size = len(vocab_list)

    while current_vocab_size < vocab_size and pair_counts:
        # 选择最佳 pair
        best_pair = None
        best_freq = -1
        for pair, cnt in pair_counts.items():
            if cnt > best_freq or (cnt == best_freq and (best_pair is None or pair > best_pair)):
                best_pair = pair
                best_freq = cnt

        if best_pair is None or best_freq <= 0:
            break

        a, b = best_pair
        new_symbol = a + b

        merges.append((a, b))
        vocab_list.append(new_symbol)
        current_vocab_size += 1

        affected_indices = list(pair_to_word_idx.get(best_pair, set()))
        if not affected_indices:
            pair_counts.pop(best_pair, None)
            pair_to_word_idx.pop(best_pair, None)
            continue

        for idx in affected_indices:
            if idx >= len(words):
                continue
            w = words[idx]
            f = freqs[idx]
            if len(w) < 2:
                continue

            old_pairs = [(w[i], w[i+1]) for i in range(len(w)-1)]
            for pair in old_pairs:
                cnt = pair_counts.get(pair, 0)
                if cnt <= f:
                    pair_counts.pop(pair, None)
                else:
                    pair_counts[pair] = cnt - f
                s = pair_to_word_idx.get(pair)
                if s:
                    s.discard(idx)
                    if len(s) == 0:
                        pair_to_word_idx.pop(pair, None)

            # 应用 merge
            new_w = []
            i = 0
            changed = False
            while i < len(w):
                if i < len(w) - 1 and w[i] == a and w[i+1] == b:
                    new_w.append(new_symbol)
                    i += 2
                    changed = True
                else:
                    new_w.append(w[i])
                    i += 1
            words[idx] = new_w

            if not changed:
                continue

            for j in range(len(new_w)-1):
                p = (new_w[j], new_w[j+1])
                pair_counts[p] += f
                pair_to_word_idx[p].add(idx)

        pair_counts.pop(best_pair, None)
        pair_to_word_idx.pop(best_pair, None)

    vocab: Dict[int, bytes] = {i: v for i, v in enumerate(vocab_list)}
    return vocab, merges

