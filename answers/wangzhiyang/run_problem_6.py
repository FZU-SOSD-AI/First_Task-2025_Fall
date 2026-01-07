# 导入所需的系统与工具库
import time  # 用于计算代码执行时间（如训练耗时、编码耗时）
import os   # 用于处理文件路径（如拼接数据文件路径）
import random  # 用于随机采样文档（确保可复现性时会固定种子）
# 从自定义模块导入BPE训练函数和Tokenizer类，用于构建和使用字节对编码分词器
from tokenizer import train_bpe, Tokenizer

def run_problem_6():
    """
    问题6的主函数：完成BPE分词器训练、文档采样、编码实验及结果分析
    核心目标：评估BPE分词器的压缩比、编码吞吐量，并解释uint16适合存储token ID的原因
    """

    input_path = os.path.join("wangzhiyang", "TinyStoriesV2-GPT4-valid.txt")
    vocab_size = 10000  # BPE分词器的目标词汇表大小（包含基础字符和合并后的子词）
    special_tokens = ["<|endoftext|>"]  # 特殊标记：用于标识文本结束（如文档分隔符）

    # 打印训练开始信息，告知用户当前训练的数据源和词汇表大小
    print(f"Training BPE on {input_path} with vocab_size={vocab_size}...")
    
    # 2. 训练BPE分词器
    start_train = time.time()  # 记录训练开始时间（用于计算训练耗时）
    # 调用train_bpe函数训练分词器：输入数据路径、词汇表大小、特殊标记
    # 返回值：vocab（词汇表，记录所有子词及其对应的ID）、merges（合并规则，记录BPE的子词合并历史）
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    end_train = time.time()  # 记录训练结束时间
    # 打印训练耗时（保留2位小数），让用户了解训练效率
    print(f"Training completed in {end_train - start_train:.2f} seconds.")

    # 初始化Tokenizer实例：传入训练好的词汇表、合并规则和特殊标记，用于后续文本编码
    tokenizer = Tokenizer(vocab, merges, special_tokens)

    # 3. 随机采样10个文档（用于后续编码实验）
    print("Sampling 10 documents...")
    # 以UTF-8编码读取数据集文件，获取完整文本内容
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # 按特殊标记"<|endoftext|>"分割文本，得到单个文档列表
    # 同时过滤空字符串（避免分割后产生无意义的空文档），并去除每个文档前后的空白字符
    documents = [doc.strip() for doc in text.split("<|endoftext|>") if doc.strip()]
    
    # 处理文档数量不足10的情况：若文档总数少于10，使用所有文档；否则随机采样10个
    if len(documents) < 10:
        print(f"Warning: Only found {len(documents)} documents. Using all of them.")
        sampled_docs = documents
    else:
        # 设置随机种子为42（固定种子确保每次运行采样结果一致，实验可复现）
        random.seed(42)
        # 从文档列表中无放回采样10个文档
        sampled_docs = random.sample(documents, 10)

    # 4. 编码实验：计算压缩比和吞吐量
    total_bytes = 0  # 累计所有采样文档的UTF-8字节数（用于计算压缩比）
    total_tokens = 0  # 累计所有采样文档的编码后token数量（用于计算压缩比）
    start_encode = time.time()  # 记录编码开始时间（用于计算吞吐量）
    
    # 遍历每个采样文档，分别计算字节数和token数
    for doc in sampled_docs:
        # 计算当前文档的UTF-8字节数（原始文本的存储大小）
        doc_bytes = doc.encode("utf-8")
        total_bytes += len(doc_bytes)
        
        # 使用训练好的分词器对文档进行编码：将文本转换为token ID列表
        ids = tokenizer.encode(doc)
        total_tokens += len(ids)
        
    end_encode = time.time()  # 记录编码结束时间
    encode_time = end_encode - start_encode  # 计算总编码耗时

    # 5. 实验结果计算
    # 压缩比：原始字节数 / token数（表示每个token平均对应多少字节，值越高压缩效果越好）
    # 避免除以零：若total_tokens为0（极端情况，如所有文档为空），压缩比设为0
    compression_ratio = total_bytes / total_tokens if total_tokens > 0 else 0
    # 吞吐量：总字节数 / 编码耗时（表示每秒能编码多少字节，值越高编码效率越高）
    # 避免除以零：若encode_time为0（极端情况，编码耗时极短），吞吐量设为0
    throughput = total_bytes / encode_time if encode_time > 0 else 0

    # 6. 整理输出结果（包含压缩比、吞吐量、uint16适用性解释）
    output = []
    output.append("Problem 6 Results:")
    output.append("-" * 20)  # 分隔线，提升结果可读性
    # (a) 压缩比相关结果：展示压缩比、总字节数、总token数
    output.append(f"(a) Compression Ratio: {compression_ratio:.2f} bytes/token")
    output.append(f"    Total Bytes: {total_bytes}")
    output.append(f"    Total Tokens: {total_tokens}")
    output.append("")  # 空行，分隔不同部分结果
    # (b) 吞吐量相关结果：展示吞吐量、总编码耗时
    output.append(f"(b) Throughput: {throughput:.2f} bytes/second")
    output.append(f"    Total Time: {encode_time:.4f} seconds")
    output.append("")  # 空行，分隔不同部分结果
    # (c) 解释uint16适合存储token ID的原因（核心：取值范围覆盖需求+内存高效）
    output.append("(c) Why uint16 is suitable for 10K or 32K vocab size?")
    output.append("    A uint16 (unsigned 16-bit integer) can store values from 0 to 65,535 (2^16 - 1).")
    output.append("    Since our vocabulary size is 10,000 (or even 32,000), all possible token IDs")
    output.append("    fit comfortably within the range of a uint16.")
    output.append("    Using uint16 instead of uint32 or int64 saves memory (2 bytes vs 4 or 8 bytes per token)")
    output.append("    and is sufficient for vocabularies up to ~65K.")

    # 打印所有结果（用换行符连接列表元素，确保格式整洁）
    print("\n".join(output))

    # 7. 保存结果到文件（便于后续查看或分析）
    with open("problem_6_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(output))
    print("\nResults saved to problem_6_results.txt")

# 程序入口：当脚本被直接运行时，执行run_problem_6函数（若被导入则不执行）
if __name__ == "__main__":
    run_problem_6()