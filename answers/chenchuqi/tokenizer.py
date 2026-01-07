import json
import os
import regex
from typing import Dict, List, Tuple, Optional, Iterable, Iterator
from collections import defaultdict

# --- 核心算法 ---

def get_stats(ids_list: List[List[int]], counts: List[int]) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], Dict[int, int]]]:
    """初始全量统计"""
    stats = defaultdict(int)
    pair_index = defaultdict(lambda: defaultdict(int))
    
    for idx, (ids, freq) in enumerate(zip(ids_list, counts)):
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i+1])
            stats[pair] += freq
            pair_index[pair][idx] += 1
    return stats, pair_index

def train_bpe(data: str, vocab_size: int, special_tokens: Optional[List[str]] = None) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    # 1. 初始化 Vocab (0-255)
    encoder = {bytes([i]): i for i in range(256)}
    decoder = {i: bytes([i]) for i in range(256)}
    
    special_token_set = set()
    if special_tokens:
        for token in special_tokens:
            token_bytes = token.encode('utf-8')
            if token_bytes not in encoder:
                new_id = len(encoder)
                encoder[token_bytes] = new_id
                decoder[new_id] = token_bytes
                special_token_set.add(token)

    # 2. 预处理文本 (严格遵循图片中的 "先 split 再 findall" 策略)
    PAT_STR = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pat = regex.compile(PAT_STR)

    training_data_chunks = []
    if special_token_set:
        # 使用正则分割特殊 token
        escaped_specials = [regex.escape(t) for t in special_tokens]
        special_pat = regex.compile(f"({'|'.join(escaped_specials)})")
        parts = special_pat.split(data)
        for part in parts:
            if part in special_token_set:
                continue # 特殊字符不参与 BPE 统计
            if part:
                training_data_chunks.extend(pat.findall(part))
    else:
        training_data_chunks = pat.findall(data)

    # 3. 统计词频
    word_counts_map = defaultdict(int)
    for w in training_data_chunks:
        word_counts_map[w.encode('utf-8')] += 1
            
    # 排序：这里按频率降序，频率相同按字节序升序
    # 这虽然不是主要的 tie-breaker，但能保证处理顺序的确定性
    sorted_words = sorted(word_counts_map.keys(), key=lambda x: (-word_counts_map[x], x))
    
    word_ids_list = [[encoder[bytes([b])] for b in w_bytes] for w_bytes in sorted_words]
    word_freqs = [word_counts_map[w] for w in sorted_words]
    
    # 4. 构建初始索引
    stats, pair_index = get_stats(word_ids_list, word_freqs)
    
    merges = []
    current_vocab_size = len(decoder)
    
    # 5. 主循环
    while current_vocab_size < vocab_size:
        # 清理无效键 (安全气囊)
        garbage = [k for k, v in stats.items() if v <= 0]
        for k in garbage: del stats[k]

        if not stats:
            break
            
        # --- 核心修正：Tie-breaking (严格遵循图片提示) ---
        # 1. 使用 max()
        # 2. key = (freq, (bytes1, bytes2))
        # 这意味着：优先选频率高的；频率一样时，选字节序列字典序更大的！
        # 之前的代码用了 min 或者比较 ID，这正是导致 (b' ', b'd') vs (b' a', b'nd') 差异的原因。
        best_pair = max(stats, key=lambda p: (
            stats[p],               # 第一优先级：频率
            decoder[p[0]],          # 第二优先级：第一个Token的字节序
            decoder[p[1]]           # 第三优先级：第二个Token的字节序
        ))
        
        p0, p1 = best_pair
        merges.append((decoder[p0], decoder[p1]))
        
        new_id = current_vocab_size
        new_token_bytes = decoder[p0] + decoder[p1]
        decoder[new_id] = new_token_bytes
        encoder[new_token_bytes] = new_id
        
        # --- 增量更新 (全量 Diff 策略，保持正确性) ---
        indices_to_update = pair_index[best_pair]
        # 复制 keys 防止遍历时修改字典
        indices_list = list(indices_to_update.keys())
        
        for word_idx in indices_list:
            ids = word_ids_list[word_idx]
            freq = word_freqs[word_idx]
            
            # 1. 撤销旧统计
            if len(ids) >= 2:
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i+1])
                    stats[pair] -= freq
                    pair_index[pair][word_idx] -= 1
                    if pair_index[pair][word_idx] == 0:
                        del pair_index[pair][word_idx]

            # 2. 执行合并
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == p0 and ids[i+1] == p1:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            word_ids_list[word_idx] = new_ids
            
            # 3. 应用新统计
            if len(new_ids) >= 2:
                for i in range(len(new_ids) - 1):
                    pair = (new_ids[i], new_ids[i+1])
                    stats[pair] += freq
                    pair_index[pair][word_idx] += 1
            
        # 显式清理 best_pair
        if best_pair in stats: del stats[best_pair]
        
        # 打印进度 (Problem 4 要求)
        if current_vocab_size % 100 == 0 or current_vocab_size == vocab_size:
            print(f"[I] Iter {len(merges)}: merged {best_pair} | vocab_size={current_vocab_size}")

        current_vocab_size += 1
        
    return decoder, merges

# --- Tokenizer 类 ---

class BPE_Tokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]], special_tokens: Optional[List[str]] = None):
        # 存储 merges 及其 rank (优先级)
        self.merges = {pair: i for i, pair in enumerate(merges)}
        self.vocab = vocab 
        self.encoder = {v: k for k, v in vocab.items()}
        self.pat = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        
        self.special_tokens = set(special_tokens) if special_tokens else set()
        self.special_pattern = None
        self.special_encoder = {}
        
        if self.special_tokens:
            for t in special_tokens:
                 t_bytes = t.encode('utf-8')
                 if t_bytes in self.encoder:
                     self.special_encoder[t] = self.encoder[t_bytes]
            
            valid_specials = [t for t in self.special_tokens if t in self.special_encoder]
            if valid_specials:
                # 按长度降序，保证最长匹配
                pattern_str = "|".join(map(regex.escape, sorted(valid_specials, key=len, reverse=True)))
                self.special_pattern = regex.compile(f"({pattern_str})")

        self.cache = {}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: Optional[List[str]] = None):
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            vocab_json = json.load(f)
        
        vocab = {}
        for k, v in vocab_json.items():
            vocab[int(k)] = v.encode('utf-8').decode('unicode_escape').encode('latin1')

        merges = []
        with open(merges_filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if not line: continue
                parts = line.split(' ')
                if len(parts) == 2:
                    p1 = parts[0].encode('utf-8').decode('unicode_escape').encode('latin1')
                    p2 = parts[1].encode('utf-8').decode('unicode_escape').encode('latin1')
                    merges.append((p1, p2))
        
        return cls(vocab, merges, special_tokens)

    def save(self, vocab_path: str, merges_path: str):
        vocab_json = {k: v.decode('latin1').encode('unicode_escape').decode('utf-8') for k, v in self.vocab.items()}
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(vocab_json, f, ensure_ascii=False, indent=2)
            
        with open(merges_path, 'w', encoding='utf-8') as f:
            for p1, p2 in self.merges:
                p1_str = p1.decode('latin1').encode('unicode_escape').decode('utf-8')
                p2_str = p2.decode('latin1').encode('unicode_escape').decode('utf-8')
                f.write(f"{p1_str} {p2_str}\n")

    def _bpe_merge(self, word_bytes: bytes) -> List[int]:
        if word_bytes in self.cache: return self.cache[word_bytes]
        ids = [self.encoder[bytes([b])] for b in word_bytes]
        
        while len(ids) >= 2:
            stats = {}
            for i in range(len(ids) - 1):
                pair = (self.vocab[ids[i]], self.vocab[ids[i+1]])
                if pair in self.merges:
                    stats[pair] = self.merges[pair] # value 是 rank
            
            if not stats:
                break
            
            # Encode 时：我们要找 rank 最小的（即最先被训练出来的）合并规则
            # 这与 train 时的 max 并不冲突，train 是决定谁先诞生，encode 是按诞生顺序执行
            best_pair = min(stats, key=stats.get)
            
            p1, p2 = best_pair
            merged_bytes = p1 + p2
            # 必须重新查表获取 ID，因为 ID 不是简单的 p1_id + p2_id
            if merged_bytes in self.encoder:
                new_id = self.encoder[merged_bytes]
            else:
                # 理论上不会发生，除非 merges 和 vocab 不匹配
                break

            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (self.vocab[ids[i]] == p1) and (self.vocab[ids[i+1]] == p2):
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
            
        self.cache[word_bytes] = ids
        return ids

    def encode(self, text: str) -> List[int]:
        token_ids = []
        if self.special_pattern:
            chunks = self.special_pattern.split(text)
            for i, chunk in enumerate(chunks):
                if i % 2 == 1: 
                    if chunk in self.special_encoder:
                         token_ids.append(self.special_encoder[chunk])
                elif chunk:
                    for word in self.pat.findall(chunk):
                        token_ids.extend(self._bpe_merge(word.encode('utf-8')))
        else:
            for word in self.pat.findall(text):
                token_ids.extend(self._bpe_merge(word.encode('utf-8')))
        return token_ids
        
    def encode_iterable(self, text_iterable: Iterable[str]) -> Iterator[int]:
        for text in text_iterable:
            yield from self.encode(text)

    def decode(self, ids: List[int]) -> str:
        res = b"".join([self.vocab[i] for i in ids])
        return res.decode('utf-8', errors='replace')

if __name__ == "__main__":
    # 简单自测
    test_text = "Hello world"
    vocab, merges = train_bpe(test_text, 300)
    print(f"Test done. Merges: {len(merges)}")