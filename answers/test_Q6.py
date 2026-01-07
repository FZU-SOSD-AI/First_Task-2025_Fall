import time
import sys
from pathlib import Path

# 解决模块导入问题
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from answers.test_Q5 import Tokenizer

# 所有逻辑都放在这个 test_ 开头的函数里
def test_tokenizer_performance():
    # 1. 定义 input_file
    input_file = str(project_root / "tests" / "TinyStoriesV2-GPT4-valid.txt")

    # 2. 定义 docs
    with open(input_file, "r", encoding="utf-8") as f:
        docs = f.readlines()
    docs = docs[:10]

    # 3. 定义 tokenizer
    vocab_path = str(project_root / "bpe_output" / "bpe_output" / "vocab.pkl")
    merges_path = str(project_root / "bpe_output" / "bpe_output" / "merges.pkl")
    tokenizer = Tokenizer.from_files(vocab_path, merges_path, special_tokens=["<<<<|endoftext|>"])

    # 4. 处理文档
    total_bytes = 0
    total_tokens = 0
    start = time.time()

    for doc in docs:
        doc_bytes = doc.encode("utf-8")
        total_bytes += len(doc_bytes)
        
        token_ids = tokenizer.encode(doc)
        total_tokens += len(token_ids)

    # 5. 计算结果
    end = time.time()
    duration = end - start
    throughput = total_tokens / duration
    compression_ratio = total_bytes / (total_tokens * 4)

    # 6. 输出结果
    print(f"处理文档数：{len(docs)}")
    print(f"总字节数：{total_bytes}")
    print(f"总 token 数：{total_tokens}")
    print(f"吞吐（token/秒）：{throughput:.2f}")
    print(f"压缩率：{compression_ratio:.2f}")

    # 7. pytest 断言
    assert throughput > 0
    assert compression_ratio > 0

if __name__ == "__main__":
    test_tokenizer_performance()