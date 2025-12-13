import time
import os
from bpe import train_bpe
from tokenizer import Tokenizer

INPUT_PATH = "TinyStoriesV2-GPT4-valid.txt"
VOCAB_SIZE = 10000  # 题目要求
SPECIAL_TOKENS = ["<|endoftext|>"]
NUM_DOCS = 10  # 抽样数


def get_tiny_stories_samples(path, n):
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()

    # TinyStories 用 <|endoftext|> 分隔文档
    # 我们用split切分，并过滤掉无意义空白符
    docs = content.split("<|endoftext|>")
    docs = [d.strip() for d in docs if d.strip()]
    return docs[:n]


def main():
    # 训练/获取 Tokenizer
    print(f"训练 BPE 分词器 (Vocab Size: {VOCAB_SIZE})")
    # 调用 Problem 4 写好的逻辑
    vocab, merges = train_bpe(INPUT_PATH, VOCAB_SIZE, SPECIAL_TOKENS)

    # 实例化 Problem 5 写好的类
    tokenizer = Tokenizer(vocab, merges, SPECIAL_TOKENS)
    print("Tokenizer准备就绪\n")

    # 获取测试数据
    docs = get_tiny_stories_samples(INPUT_PATH, NUM_DOCS)
    print(f"抽取 {len(docs)} 个文档用于测试。\n")

    # 开始实验
    total_bytes = 0
    total_tokens = 0

    # 奇妙的输出格式化方法，已严肃学习
    print("-" * 20)
    print(f"{'文档ID':<8} | {'字节数':<10} | {'Token数':<10} | {'压缩率':<10}")
    print("-" * 20)

    start_time = time.time()

    for i, doc in enumerate(docs):
        # 计算原始字节大小 (UTF-8)
        doc_bytes = len(doc.encode('utf-8'))

        # 编码
        ids = tokenizer.encode(doc)
        num_tokens = len(ids)

        # 累加
        total_bytes += doc_bytes
        total_tokens += num_tokens

        ratio = doc_bytes / num_tokens if num_tokens > 0 else 0
        print(f"{i + 1:<8} | {doc_bytes:<10} | {num_tokens:<10} | {ratio:.2f}X")

    end_time = time.time()
    elapsed_time = end_time - start_time

    # 计算最终指标
    avg_compression = total_bytes / total_tokens if total_tokens > 0 else 0
    throughput = total_bytes / elapsed_time if elapsed_time > 0 else 0

    print("-----实验结果-----")
    print(f"总处理字节: {total_bytes}")
    print(f"总生成Token: {total_tokens}")
    print(f"总耗时:     {elapsed_time:.5f} 秒")
    print(f"\n(a) 平均压缩率: {avg_compression:.5f} bytes/token")
    print(f"(b) 吞吐量:     {throughput:.5f} bytes/second ({throughput / 1024 / 1024:.2f} MB/s)")
    print("-" * 40)


if __name__ == "__main__":
    main()