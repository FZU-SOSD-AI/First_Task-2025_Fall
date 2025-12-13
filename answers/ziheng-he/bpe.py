import regex as re
from collections import defaultdict, Counter
from typing import Dict, List, Tuple

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

# 统计当前所有词中相邻字符对 (pair) 的频率
def get_stats(word_counts: Dict[Tuple[int, ...], int]) -> Dict[Tuple[int, int], int]:
    # 默认值为0的字典
    stats = defaultdict(int)
    for word, freq in word_counts.items():
        # 遍历单词中的所有相邻对
        for i in range(len(word) - 1):
            stats[(word[i], word[i + 1])] += freq
    return stats


def merge_vocab(
        # 我们准备合并的字节
        pair: Tuple[int, int],
        # 新生成的 token ID
        new_token_id: int,
        word_counts: Dict[Tuple[int, ...], int]
) -> Dict[Tuple[int, ...], int]:

    new_word_counts = {}
    p0, p1 = pair

    for word, freq in word_counts.items():
        if p0 not in word:
            new_word_counts[word] = freq
            continue

        # 遍历单词进行替换
        new_word = []
        i = 0
        while i < len(word):
            # 检查是否匹配当前 pair
            if i < len(word) - 1 and word[i] == p0 and word[i + 1] == p1:
                new_word.append(new_token_id)
                i += 2  # 跳过被合并的两个元素
            else:
                new_word.append(word[i])
                i += 1

        new_word_counts[tuple(new_word)] = freq

    return new_word_counts


def train_bpe(
        input_path: str,
        vocab_size: int,
        special_tokens: List[str]
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:


    # 词汇表初始化
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256

    # 将特殊 Token 加入词表
    # "Special tokens... must be added to the vocabulary"
    # 这些 Token 占据 ID，但不参与后续的Merge
    for st in special_tokens:
        vocab[next_id] = st.encode("utf-8")
        next_id += 1

    # 初始词表已经达到或超过目标大小，直接返回
    if len(vocab) >= vocab_size:
        return vocab, []

    # 读取并预分词
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # 处理特殊Token
    # "Pre-tokenization... merges should not cross boundaries"
    # 不要越界
    if special_tokens:
        # 构造正则
        # 捕获特殊Token
        # 不捕获也完全没事，这里是出于接下来的推理部分的代码一致性
        pattern = "(" + "|".join(re.escape(k) for k in special_tokens) + ")"
        parts = re.split(pattern, text)
    else:
        parts = [text]

    # 过滤掉特殊Token
    # 词块
    text_chunks = [p for p in parts if p and p not in special_tokens]

    # 计算初始词频
    # 参考 Example 中 "{low: 5, lower: 2...}" 的做法
    word_counts = {}

    for chunk in text_chunks:

        words_list = PAT.findall(chunk)

        # 遍历找到的每一个单词字符串
        for word_str in words_list:

            word_bytes = word_str.encode("utf-8")

            # 比如 b'low' -> (108, 111, 119)
            word_tuple = tuple(word_bytes)

            # 初始计数
            if word_tuple in word_counts:
                word_counts[word_tuple] += 1
            else:
                word_counts[word_tuple] = 1

    merges = []
    num_merges = vocab_size - len(vocab)

    # 主循环
    for i in range(num_merges):
        # 统计当前所有Pair的频率
        stats = get_stats(word_counts)

        # 如果没有 Pair 可合并了，提前退出
        # 单词都已经变成了单个Token例如 [(356,), (421,)]
        if not stats:
            break

        # 平局决胜逻辑:
        # "If multiple byte pairs have tied highest frequency, choose the lexicographically greater pair."
        # Primary Key: 频率 (stats[p])，取最大值。
        # Secondary Key: 字节对的字典序。
        best_pair = max(
            stats.keys(),
            key=lambda p: (stats[p], vocab[p[0]], vocab[p[1]])
        )

        # 更新词汇表
        # 获取合并后的字节序列
        new_token_bytes = vocab[best_pair[0]] + vocab[best_pair[1]]
        vocab[next_id] = new_token_bytes

        # 记录合并规则
        # 记录的是合并前的两个 Token 的字节序列
        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

        # 执行合并
        # 更新 word_counts 字典，将 best_pair 替换为 next_id
        word_counts = merge_vocab(best_pair, next_id, word_counts)

        next_id += 1

    return vocab, merges