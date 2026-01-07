import time
import tracemalloc
from bpe import train_bpe

def tiny_stories_run_bpe():
    # 配置参数
    INPUT_PATH = "TinyStoriesV2-GPT4-valid.txt"
    VOCAB_SIZE = 5000
    SPECIAL_TOKENS = ["<|endoftext|>"]

    print(f"Start training BPE in {INPUT_PATH} ...")
    print(f"Vocab Size: {VOCAB_SIZE}")
    print("-" * 30)

    # 开始监控
    tracemalloc.start()  # 开始跟踪内存分配
    start_time = time.time()  # 开始计时

    # 运行训练
    vocab, merges = train_bpe(INPUT_PATH, VOCAB_SIZE, SPECIAL_TOKENS)

    # 结束监控
    end_time = time.time()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 计算统计数据
    elapsed_time = end_time - start_time
    peak_mem_mb = peak_mem / (1024 * 1024)  # 转换为 MB

    print(f"训练完成！")
    print(f"总耗时: {elapsed_time:.2f} 秒")
    print(f"内存峰值占用: {peak_mem_mb:.2f} MB")
    print("-" * 30)

    # 找出最长的 Token
    # vocab.values() 是 bytes 对象
    # 按字节长度排序，找出最长的
    longest_token_bytes = max(vocab.values(), key=len)

    print(f"最长的 Token (Bytes): {longest_token_bytes}")
    print(f"最长的 Token 字节长度: {len(longest_token_bytes)}")

    # 尝试解码打印
    print(f"最长的 Token (解码后): {longest_token_bytes.decode('utf-8')}")



if __name__ == "__main__":
    tiny_stories_run_bpe()