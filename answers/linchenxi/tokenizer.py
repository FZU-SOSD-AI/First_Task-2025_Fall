import json #用来 读取 vocab.json文件（token → id 的映射）
import re #Python 内置正则表达式模块，用于预分词（pre-tokenization）
from typing import Iterable, Iterator #只是类型标注,不影响运行逻辑,用在encode_iterable函数里

#定义一个分词器类，包含：初始化、BPE 合并、encode、decode 等功能
class Tokenizer:
    #三、初始化函数 __init__
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        """
        初始化分词器。

        Args:
            vocab: token ID 到 bytes 的映射字典，token_id → bytes
            merges: 合并规则列表，每一项是 (byte1, byte2) 的元组，BPE 合并规则 (byte1, byte2)
            special_tokens: 特殊 token 字符串列表，如 <pad> <eos> 这种特殊 token
        """
        self.vocab = vocab #保存词表，ID → bytes
        # 创建反向词表：token -> token ID，encode 时非常重要；items是python里dict的方法，返回字典中所有(key, value)对的“视图对象”
        self.vocab_inverse = {v: k for k, v in vocab.items()}
        
        #保存BPE合并规则列表
        self.merges = merges
        # 创建合并规则的rank字典，用于快速查找优先级(pair -> rank)；给每条merge规则一个rank（优先级），越靠前，rank越小，优先合并
        #enumerate()是Python内置函数，返回：(索引, 元素)
        self.merges_ranks = {pair: i for i, pair in enumerate(merges)}
        
        # 确保特殊token按长度降序排列，防止：<|endoftext|>被拆成<|end + oftext|>
        self.special_tokens = sorted(special_tokens, key=len, reverse=True) if special_tokens else []
        #用set是为了O(1)查询，判断当前字符串是不是特殊token
        self.special_tokens_set = set(self.special_tokens)
        
        #四、GPT-2 预分词正则
        # 预编译 GPT-2 标准正则表达式
        # 使用 VERBOSE 模式以确保结构清晰，并准确复刻 GPT-2 的逻辑
        # 注意：在 VERBOSE 模式下，普通空格会被忽略，必须使用 \ 来转义空格
        self.pat = re.compile(r"""
            's|'t|'re|'ve|'m|'ll|'d|     # 常见缩写 (Contractions)
            \ ?[^\W\d_]+|                # 单词 (Letters)，可选前导空格
            \ ?\d+|                      # 数字 (Numbers)，可选前导空格
            \ ?(?:[^\s\w]|_)+|           # 标点 (Punctuation)，可选前导空格 (包含下划线)
            \s+(?!\S)|                   # 尾部空白/换行 (Trailing whitespace)
            \s+                          # 其他空白 (Other whitespace)
        """, re.VERBOSE)                 #开启VERBOSE模式，注释不会影响正则匹配
        
        #五、特殊 token 的 split 正则
        # 缓存特殊 token 的 pattern，用于 split
        if self.special_tokens: #如果定义了特殊的token
            #构造一个 用于split的正则，把特殊token原样切出来，不参与BPE
            self.special_pattern = re.compile(
                "(" + "|".join(re.escape(k) for k in self.special_tokens) + ")"
            ) 
        else:  #没有特殊token就不用split
            self.special_pattern = None

    #六、从文件加载分词器 from_files
    #类方法，用来从vocab.json+merges.txt构建Tokenizer
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        """
        从文件加载分词器。
        """
        #读取vocab.json，
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            raw_vocab = json.load(f) #json.load(f)是：从“文件对象f”中读取JSON内容，并转换成Python对象。
            
        vocab = {} #新建真正要用的vocab
        for token, _id in raw_vocab.items(): #遍历 json 中的 token 和 id
            #将json中的字符串 → bytes，转换成：id → bytes
            vocab[int(_id)] = token.encode('utf-8')

        merges = [] #存BPE合并规则
        with open(merges_filepath, 'r', encoding='utf-8') as f: #读取 merges.txt
            for line in f: 
                line = line.strip() #去掉首尾空白
                if not line or line.startswith('#'):
                    continue #跳过空行和注释
                parts = line.split() #一行应当是两个 token
                if len(parts) == 2:
                    merges.append((parts[0].encode('utf-8'), parts[1].encode('utf-8'))) #把前面分开的字符串转成 bytes,加入 merges 列表

        return cls(vocab, merges, special_tokens) #返回一个 Tokenizer 实例

    #七、BPE 合并 _bpe
    def _bpe(self, token_bytes: list[bytes]) -> list[bytes]: #输入：字节序列，输出：合并后的token bytes
        """
        对字节列表应用 BPE 合并规则。
        """
        #一个字节不用合并
        if len(token_bytes) <= 1:
            return token_bytes 

        #当前正在处理的 token 列表
        word = list(token_bytes)
        
        while len(word) >= 2:
            # 1. 找出当前所有相邻对，枚举所有相邻二元组
            pairs = [(word[i], word[i+1]) for i in range(len(word) - 1)]
            
            # 2. 找到在 merges 中 rank 最小（最靠前）的一对，不在 merges 里的 pair → inf（无穷大）
            bigram = min(pairs, key=lambda pair: self.merges_ranks.get(pair, float('inf')))
            
            # 如果找到的最小 rank 是 inf，说明所有 pairs 都不在合并规则中，停止
            if bigram not in self.merges_ranks:
                break
            
            # 3. 执行合并
            first, second = bigram
            new_word = [] #存合并后的结果
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i+1] == second: #找到要合并的位置
                    new_word.append(first + second) #真正执行合并
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            #更新 token 列表，继续下一轮 BPE
            word = new_word 
            
        return word

    #八、encode：文本 → token id
    def encode(self, text: str) -> list[int]:
        """
        将字符串编码为 token ID 列表。
        """

        #空字符串直接返回
        if not text:
            return []

        # 1. 处理特殊 token
        if self.special_pattern:
            parts = self.special_pattern.split(text) #把特殊 token 切出来，保证它们不会被拆
        else:
            parts = [text]

        ids = [] #最终输出的 token id 列表
        for part in parts:
            if not part:
                continue
            
            # 特殊 token 直接转换，特殊 token 直接查 vocab
            if part in self.special_tokens_set:
                part_bytes = part.encode("utf-8")
                if part_bytes in self.vocab_inverse:
                    ids.append(self.vocab_inverse[part_bytes])
                continue
            
            # 2. 预分词 (Pre-tokenize)
            tokens = re.findall(self.pat, part)
            
            for token in tokens:
                # 将字符串转换为 UTF-8 字节列表，字符串 → UTF-8 → 单字节列表
                token_bytes = [bytes([b]) for b in token.encode("utf-8")]
                
                # 3. 应用合并 (Apply merges)
                merged_tokens = self._bpe(token_bytes)
                
                # 4. 映射到 ID
                for t in merged_tokens:
                    if t in self.vocab_inverse:
                        ids.append(self.vocab_inverse[t]) #bytes → token id
                    else:
                        # Fallback: 逐字节查找
                        #如果合并后的token不在vocab，退化成byte-level（只剩一个字节）
                        for byte_val in t:
                             byte_key = bytes([byte_val])
                             if byte_key in self.vocab_inverse:
                                 ids.append(self.vocab_inverse[byte_key])
        
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        流式编码，适用于大文件。
        """
        #一行一行编码
        for line in iterable:
            yield from self.encode(line) 

    def decode(self, ids: list[int]) -> str:
        """
        将 token ID 列表解码为字符串。
        """
        #id → bytes，拼成字节流（有顺序，字节连在一起，中间没有“字符”的概念）
        byte_data = b"".join(self.vocab[i] for i in ids if i in self.vocab) 
        return byte_data.decode("utf-8", errors="replace") #bytes → 字符串，非法字符用 � 替换
