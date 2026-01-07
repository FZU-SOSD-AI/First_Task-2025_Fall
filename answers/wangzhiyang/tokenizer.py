import regex as re
import os
from collections import Counter
from typing import List, Tuple, Dict, Iterable, Iterator, Any

# GPT-2 pattern
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def get_stats(ids_list: List[List[int]]) -> Dict[Tuple[int, int], int]:
    """
    Given a list of word sequences (each is a list of integer token IDs),
    return a dictionary of pair frequencies.
    """
    counts = Counter()
    for ids in ids_list:
        for pair in zip(ids, ids[1:]):
            counts[pair] += 1
    return counts

def merge_ids(ids_list: List[List[int]], pair: Tuple[int, int], idx: int) -> List[List[int]]:
    """
    Replace all occurrences of `pair` with `idx` in `ids_list`.
    """
    new_ids_list = []
    p0, p1 = pair
    for ids in ids_list:
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == p0 and ids[i+1] == p1:
                new_ids.append(idx)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        new_ids_list.append(new_ids)
    return new_ids_list

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: List[str],
    **kwargs,
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """
    Train a BPE tokenizer.
    """
    # Read text
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Initialize vocab with 256 bytes
    vocab = {i: bytes([i]) for i in range(256)}
    
    # Add special tokens to vocab
    next_id = 256
    for st in special_tokens:
        vocab[next_id] = st.encode('utf-8')
        next_id += 1
        
    if len(vocab) > vocab_size:
        raise ValueError(f"Vocab size {vocab_size} is too small for initial bytes + special tokens")

    # Pre-tokenize
    pat = re.compile(GPT2_SPLIT_PATTERN)
    
    if special_tokens:
        escaped_special = [re.escape(st) for st in special_tokens]
        special_pat = re.compile(f"({'|'.join(escaped_special)})")
        parts = special_pat.split(text)
    else:
        parts = [text]

    words = []
    for part in parts:
        if part in special_tokens:
            continue
        if not part:
            continue
        words.extend(pat.findall(part))
    
    word_counts = Counter(words)
    
    data = []
    for word, freq in word_counts.items():
        word_bytes = word.encode('utf-8')
        data.append({'ids': list(word_bytes), 'freq': freq})
        
    merges = []
    
    # Initial stats
    stats = Counter()
    for item in data:
        ids = item['ids']
        freq = item['freq']
        for i in range(len(ids) - 1):
            stats[(ids[i], ids[i+1])] += freq
            
    # Loop until vocab size reached
    while len(vocab) < vocab_size:
        if not stats:
            break
            
        # Find best pair
        # Optimization: Only compute byte representation for ties
        max_freq = max(stats.values())
        candidates = [pair for pair, freq in stats.items() if freq == max_freq]
        
        # Tie breaking: lexicographically greater pair of BYTES
        # We compare the tuple of bytes (vocab[p0], vocab[p1])
        best_pair = max(candidates, key=lambda p: (vocab[p[0]], vocab[p[1]]))
        
        # Merge
        new_token_bytes = vocab[best_pair[0]] + vocab[best_pair[1]]
        vocab[next_id] = new_token_bytes
        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))
        
        p0, p1 = best_pair
        new_id = next_id
        next_id += 1
        
        # Update data and stats in one pass
        current_stats_changes = Counter()
        
        for item in data:
            ids = item['ids']
            freq = item['freq']
            
            # Optimization: check if pair could exist
            if p0 not in ids:
                continue
                
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == p0 and ids[i+1] == p1:
                    # Found match
                    # Decrement old pairs
                    if i > 0:
                        prev = new_ids[-1]
                        current_stats_changes[(prev, p0)] -= freq
                    
                    current_stats_changes[(p0, p1)] -= freq
                    
                    if i < len(ids) - 2:
                        next_token = ids[i+2]
                        current_stats_changes[(p1, next_token)] -= freq
                        
                    # Add new token
                    new_ids.append(new_id)
                    
                    # Increment new pairs
                    if i > 0:
                        prev = new_ids[-2] # new_ids[-1] is new_id
                        current_stats_changes[(prev, new_id)] += freq
                        
                    if i < len(ids) - 2:
                        next_token = ids[i+2]
                        current_stats_changes[(new_id, next_token)] += freq
                        
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            item['ids'] = new_ids
            
        # Apply changes
        stats.update(current_stats_changes)
        
        # Remove zero or negative counts
        stats = +stats
            
    return vocab, merges


class Tokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]], special_tokens: List[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens else []
        
        # Inverse vocab for encoding
        self.vocab_inv = {v: k for k, v in vocab.items()}
        
        # Rank merges for priority
        self.merges_ranks = {pair: i for i, pair in enumerate(merges)}
        
        # Cache for regex
        self.pat = re.compile(GPT2_SPLIT_PATTERN)
        
        # Special tokens regex
        if self.special_tokens:
            # Sort by length descending to ensure longest match first
            sorted_special = sorted(self.special_tokens, key=len, reverse=True)
            # Escape special tokens
            escaped_special = [re.escape(st) for st in sorted_special]
            self.special_pat = re.compile(f"({'|'.join(escaped_special)})")
        else:
            self.special_pat = None

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: List[str] | None = None):
        import json
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            raw_vocab = json.load(f)
            vocab = {int(k): v.encode('latin-1') for k, v in raw_vocab.items()}
            
        with open(merges_filepath, 'r', encoding='utf-8') as f:
            # Assuming merges are stored as space-separated bytes in latin-1 or similar
            # But wait, if we write them as strings, we need to read them back.
            # The test uses `train-bpe-reference-merges.txt` which is space separated.
            # Let's assume standard format.
            # If the file is line-based:
            merges = []
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split(' ')
                if len(parts) == 2:
                    merges.append((parts[0].encode('latin-1'), parts[1].encode('latin-1')))
            
        return cls(vocab, merges, special_tokens)

    def _bpe(self, token_bytes: List[bytes]) -> List[bytes]:
        while len(token_bytes) >= 2:
            # Find min rank pair
            stats = {}
            for i in range(len(token_bytes) - 1):
                pair = (token_bytes[i], token_bytes[i+1])
                if pair in self.merges_ranks:
                    stats[pair] = self.merges_ranks[pair]
            
            if not stats:
                break
                
            # Best pair
            best_pair = min(stats, key=stats.get)
            
            # Merge
            new_tokens = []
            i = 0
            while i < len(token_bytes):
                if i < len(token_bytes) - 1 and (token_bytes[i], token_bytes[i+1]) == best_pair:
                    new_tokens.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_tokens.append(token_bytes[i])
                    i += 1
            token_bytes = new_tokens
            
        return token_bytes

    def encode(self, text: str) -> List[int]:
        ids = []
        
        # 1. Split by special tokens
        if self.special_pat:
            parts = self.special_pat.split(text)
        else:
            parts = [text]
            
        for part in parts:
            if part in self.special_tokens:
                part_bytes = part.encode('utf-8')
                if part_bytes in self.vocab_inv:
                    ids.append(self.vocab_inv[part_bytes])
                else:
                    pass
            elif part:
                words = self.pat.findall(part)
                for word in words:
                    word_bytes = [bytes([b]) for b in word.encode('utf-8')]
                    merged_bytes = self._bpe(word_bytes)
                    for b in merged_bytes:
                        if b in self.vocab_inv:
                            ids.append(self.vocab_inv[b])
                        else:
                            pass
                            
        return ids

    def decode(self, ids: List[int]) -> str:
        byte_parts = []
        for i in ids:
            if i in self.vocab:
                byte_parts.append(self.vocab[i])
        
        full_bytes = b"".join(byte_parts)
        return full_bytes.decode('utf-8', errors='replace')

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)
