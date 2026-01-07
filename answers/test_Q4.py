import collections
import argparse
import time
import tracemalloc
import os
import sys
import json
import pickle
import cProfile
import pstats
from typing import Dict, List, Tuple


def read_text(input_path: str) -> str:
    with open(input_path, 'r', encoding='utf-8') as f:
        return f.read()


def initialize_vocab(special_tokens: List[str]) -> Tuple[Dict[int, bytes], int]:
    vocab: Dict[int, bytes] = {}
    token_id = 0
    for token in special_tokens:
        vocab[token_id] = token.encode('utf-8')
        token_id += 1
    # add base bytes 0..255
    for i in range(256):
        vocab[token_id] = bytes([i])
        token_id += 1
    return vocab, token_id


def words_and_freqs(text: str) -> collections.Counter:
    # split on whitespace() for tokenization to words; preserve
    words = text.split()
    return collections.Counter(words)


def word_tokens_from_bytes(word: str) -> List[bytes]:
    # represent word as list of single-byte bytes (utf-8 encode
    b = word.encode('utf-8')
    return [bytes([x]) for x in b]


def compute_pair_frequencies(vocab_dict: dict) -> collections.Counter:
    pairs = collections.Counter()
    for word_info in vocab_dict.values():
        tokens = word_info['tokens']
        freq = word_info['freq']
        # count adjacent pairs
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            pairs[pair] += freq
    return pairs


def apply_merge_to_word_tokens(tokens: List[bytes], best_pair: Tuple[bytes, bytes]) -> List[bytes]:
    # Efficient linear pass to merge occurrences of best_pair
    res = []
    i = 0
    a, b = best_pair
    L = len(tokens)
    while i < L:
        if i < L - 1 and tokens[i] == a and tokens[i + 1] == b:
            res.append(a + b)
            i += 2
        else:
            res.append(tokens[i])
            i += 1
    return res


def train_bpe(
    input_path: str,
    vocab_size: int = 5000,
    special_tokens: List[str] = None,
    save_dir: str = None,
    max_iters: int = None
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """Train a BPE tokenizer.
    Returns:
        vocab: dict[token_id -> bytes]
        merges: list of (bytes, bytes) in creation order
    """
    if special_tokens is None:
        special_tokens = ['<<|endoftext|>']

    text = read_text(input_path)
    print(f"[I] Loaded {input_path} ({len(text)} characters).")

    vocab, next_token_id = initialize_vocab(special_tokens)
    base_vocab_size = next_token_id
    print(f"[I] Initialized vocab with {len(special_tokens)} special tokens + 256 base bytes.")

    if vocab_size <= base_vocab_size:
        print(f"[I] Requested vocab_size <= base_vocab_size. Returning initial vocab.")
        return vocab, []

    # build word frequency and per-word token sequences
    word_freq = words_and_freqs(text)
    vocab_dict = {}
    for w, freq in word_freq.items():
        vocab_dict[w] = {
            'freq': freq,
            'tokens': word_tokens_from_bytes(w)
        }

    merges: List[Tuple[bytes, bytes]] = []
    iter_count = 0
    # optional cap on iterations to avoid infinite loops on defective data
    if max_iters is None:
        max_iters = vocab_size - base_vocab_size

    while len(vocab) < vocab_size and iter_count < max_iters:
        iter_count += 1
        pairs = compute_pair_frequencies(vocab_dict)
        if not pairs:
            print("[I] No more pairs to merge.")
            break
        # most frequent pair
        best_pair, best_count = pairs.most_common(1)[0]
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[next_token_id] = new_token
        next_token_id += 1

        # apply merge to all words
        for w, info in vocab_dict.items():
            tokens = info['tokens']
            if len(tokens) < 2:
                continue
            # quick heuristic: only attempt apply if the pair exists (avoids unnecessary work)
            # (apply_merge_to_word_tokens will handle when pair is not present efficiently)
            # but we still need to check presence explicitly:
            merged = apply_merge_to_word_tokens(tokens, best_pair)
            info['tokens'] = merged

        if iter_count % 50 == 0 or len(vocab) >= vocab_size or not pairs:
            print(f"[I] Iter {iter_count}: merged {best_pair} (count={best_count}), vocab size={len(vocab)}")

    print(f"[I] Training finished. iterations={iter_count}, vocab size={len(vocab)}, merges={len(merges)}")
    # optionally save
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "vocab.pkl"), "wb") as f:
            pickle.dump(vocab, f)
        with open(os.path.join(save_dir, "merges.pkl"), "wb") as f:
            pickle.dump(merges, f)
        print(f"[I] Saved vocab/merges in {save_dir}")

    return vocab, merges


def find_longest_token(vocab: Dict[int, bytes]) -> Tuple[int, bytes]:
    # return (token_id, token_bytes) with max byte-length
    max_id = None
    max_tok = b""
    max_len = -1
    for tid, tok in vocab.items():
        l = len(tok)
        if l > max_len:
            max_len = l
            max_id = tid
            max_tok = tok
    return max_id, max_tok


def pretty_bytes(b: bytes) -> str:
    try:
        return b.decode('utf-8')
    except Exception:
        return f"hex:{b.hex()}"


def profile_and_run(args):
    # start memory tracing
    tracemalloc.start()

    t0 = time.perf_counter()

    # profile the training function
    profiler = cProfile.Profile()
    profiler.enable()
    vocab, merges = train_bpe(
        input_path=args.input,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
        save_dir=args.save_dir,
        max_iters=args.max_iters
    )
    profiler.disable()

    t1 = time.perf_counter()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    elapsed = t1 - t0
    print("\n" + "="*40)
    print(f"[RESULT] Training time: {elapsed:.3f} seconds")
    print(f"[RESULT] Memory: current={current/1024/1024:.3f} MB, peak={peak/1024/1024:.3f} MB")
    print(f"[RESULT] Final vocab size: {len(vocab)}")
    print(f"[RESULT] Number of merges: {len(merges)}")

    # longest token
    tid, tok = find_longest_token(vocab)
    print(f"[RESULT] Longest token id={tid}, byte-length={len(tok)}")
    # show readable representation
    try:
        decoded = tok.decode('utf-8')
        print(f"  decoded: {decoded}")
    except:
        print(f"  hex: {tok.hex()}")

    # save vocabulary and merges textual for inspection
    if args.save_dir:
        txt_vocab_path = os.path.join(args.save_dir, "vocab_readable.txt")
        with open(txt_vocab_path, "w", encoding="utf-8") as f:
            for tid in sorted(vocab.keys()):
                tokb = vocab[tid]
                line = f"{tid}) {tokb.hex()}\t"
                try:
                    line += tokb.decode('utf-8')
                except:
                    line += "non-utf8"
                f.write(line + "\n")
        print(f"[I] Wrote readable vocab to {txt_vocab_path}")

    # profiling output
    stats_file = args.stats_file or "bpe_profile_stats.txt"
    ps = pstats.Stats(profiler).sort_stats("cumulative")
    with open(stats_file, "w") as f:
        ps.stream = f
        ps.print_stats(50)  # top 50 functions
    print(f"[I] Wrote profiling stats to {stats_file}")
    # also print to stdout
    print("\n[PROFILE] Top 10 functions by cumulative time:")
    ps = pstats.Stats(profiler).sort_stats("cumulative")
    ps.print_stats(10)


def parse_args():
    p = argparse.ArgumentParser(description="Train BPE (with profiling)")
    p.add_argument("--input", "-i", required=True, help="Path to input text file")
    p.add_argument("--vocab-size", "-v", type=int, default=5000, help="Target vocab size")
    p.add_argument("--special-tokens", "-s", nargs="*", default=['<<|endoftext|>'], help="Special tokens to add")
    p.add_argument("--save-dir", default="bpe_output", help="Directory to save vocab/merges")
    p.add_argument("--max-iters", type=int, default=None, help="Max iterations (default: vocab_size - base_vocab_size)")
    p.add_argument("--stats-file", default=None, help="File to save profiling stats")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("[I] Starting BPE training with profiling.")
    print(f"[I] Input: {args.input}")
    print(f"[I] Vocab size target: {args.vocab_size}")
    print(f"[I] Special tokens: {args.special_tokens}")
    profile_and_run(args)


# ------------------------------
# pytest 测试用例
# ------------------------------
def test_read_text():
    # 测试文本读取函数
    test_content = "test bpe content"
    with open("test_temp.txt", "w", encoding="utf-8") as f:
        f.write(test_content)
    result = read_text("test_temp.txt")
    assert result == test_content
    os.remove("test_temp.txt")


def test_initialize_vocab():
    # 测试词汇表初始化
    special_tokens = ["<s>", "</s>"]
    vocab, token_id = initialize_vocab(special_tokens)
    assert len(vocab) == 2 + 256  # 2个特殊token + 256个基础字节
    assert vocab[0] == b"<s>"
    assert vocab[1] == b"</s>"
    assert vocab[2] == b"\x00"  # 第一个基础字节
    assert token_id == 2 + 256


def test_words_and_freqs():
    # 测试词频统计
    text = "a b a c a b"
    freq = words_and_freqs(text)
    assert freq["a"] == 3
    assert freq["b"] == 2
    assert freq["c"] == 1


def test_word_tokens_from_bytes():
    # 测试单词转字节列表
    word = "test"
    tokens = word_tokens_from_bytes(word)
    assert tokens == [b"t", b"e", b"s", b"t"]


def test_compute_pair_frequencies():
    # 测试字节对频率统计
    vocab_dict = {
        "test": {"tokens": [b"t", b"e", b"s", b"t"], "freq": 2},
        "best": {"tokens": [b"b", b"e", b"s", b"t"], "freq": 1}
    }
    pairs = compute_pair_frequencies(vocab_dict)
    assert pairs[(b"e", b"s")] == 2 + 1  # 2+1=3
    assert pairs[(b"s", b"t")] == 2 + 1  # 2+1=3
    assert pairs[(b"t", b"e")] == 2


def test_apply_merge_to_word_tokens():
    # 测试字节对合并
    tokens = [b"t", b"e", b"s", b"t"]
    merged = apply_merge_to_word_tokens(tokens, (b"e", b"s"))
    assert merged == [b"t", b"es", b"t"]
    merged2 = apply_merge_to_word_tokens(merged, (b"t", b"es"))
    assert merged2 == [b"tes", b"t"]


def test_find_longest_token():
    # 测试找到最长token
    vocab = {0: b"a", 1: b"ab", 2: b"abc", 3: b"ab"}
    tid, tok = find_longest_token(vocab)
    assert tid == 2
    assert tok == b"abc"


def test_pretty_bytes():
    # 测试字节转可读字符串
    assert pretty_bytes(b"test") == "test"
    assert pretty_bytes(b"\x80\x90") == "hex:8090"


def test_parse_args():
    # 测试命令行参数解析
    import sys
    sys.argv = [
        "test_Q4.py",
        "--input", "test.txt",
        "--vocab-size", "1000",
        "--special-tokens", "<s>", "</s>",
        "--save-dir", "test_output"
    ]
    args = parse_args()
    assert args.input == "test.txt"
    assert args.vocab_size == 1000
    assert args.special_tokens == ["<s>", "</s>"]
    assert args.save_dir == "test_output"