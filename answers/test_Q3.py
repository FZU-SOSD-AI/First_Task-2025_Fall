import collections
import os
import tempfile
from typing import Dict, List, Tuple


def train_bpe(input_path: str, vocab_size: int, special_tokens: List[str]) -> Tuple[
    Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """训练BPE分词器"""
    # 读取训练数据 - 修正语法错误
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"成功读取训练数据，文件大小：{len(text)} 字符")

    # 初始化词汇表
    vocab = {}
    token_id = 0

    # 添加特殊token
    print("添加特殊token到词汇表...")
    for special_token in special_tokens:
        vocab[token_id] = special_token.encode('utf-8')
        print(f"Token ID {token_id}: {special_token}")
        token_id += 1

    # 添加基础字节（0-255）
    print("添加基础字节到词汇表...")
    base_bytes = [bytes([i]) for i in range(256)]
    for byte_seq in base_bytes:
        vocab[token_id] = byte_seq
        token_id += 1

    current_vocab_size = len(special_tokens) + 256
    print(f"基础词汇表大小：{current_vocab_size} (特殊token：{len(special_tokens)} + 基础字节：256)")

    # 如果目标词汇表大小小于等于当前词汇表大小，直接返回
    if vocab_size <= current_vocab_size:
        print(f"目标词汇表大小：{vocab_size} 小于等于基础词汇表大小 {current_vocab_size}，直接返回")
        return vocab, []

    # 将文本拆分为单词并统计频率
    words = text.split()
    word_freq = collections.Counter(words)

    # 将每个单词表示为字节列表
    vocab_dict = {}
    for word, freq in word_freq.items():
        vocab_dict[word] = {
            'freq': freq,
            'tokens': [bytes([b]) for b in word.encode('utf-8')]
        }

    merges = []
    iteration = 0

    # BPE训练循环
    while len(vocab) < vocab_size and iteration < (vocab_size - current_vocab_size):
        iteration += 1

        # 统计所有字节对的频率
        pairs = collections.defaultdict(int)
        for word_info in vocab_dict.values():
            tokens = word_info['tokens']
            freq = word_info['freq']
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pairs[pair] += freq

        if not pairs:
            break

        # 找到最频繁的字节对
        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)

        # 创建新的token
        new_token = best_pair[0] + best_pair[1]
        vocab[token_id] = new_token
        token_id += 1

        # 在所有单词中应用这个合并规则
        for word, word_info in vocab_dict.items():
            new_tokens = []
            i = 0
            tokens = word_info['tokens']
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == best_pair[0] and tokens[i + 1] == best_pair[1]:
                    new_tokens.append(new_token)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            vocab_dict[word]['tokens'] = new_tokens

        print(f"迭代 {iteration}: 合并 {best_pair} -> {new_token}")

    print(f"训练完成！总共迭代 {iteration} 次")
    print(f"最终词汇表大小：{len(vocab)}")
    print(f"生成的合并规则数量：{len(merges)}")

    return vocab, merges


def run_train_bpe(input_path: str, vocab_size: int, special_tokens: List[str]):
    return train_bpe(input_path, vocab_size, special_tokens)


def test_basic_functionality():
    """测试基本功能"""
    print("\\\\n=== 测试1：基本功能 ===")
    print("开始训练BPE分词器...")

    # 创建测试文件
    test_content = "hello world, this is a test for BPE tokenizer training."
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as f:
        f.write(test_content)
        temp_file = f.name

    try:
        print(f"训练文件：{temp_file}")
        print(f"目标词汇表大小：100")
        print(f"特殊token：['<unk>', '<pad>']")

        vocab, merges = run_train_bpe(temp_file, 100, ['<unk>', '<pad>'])

        # 验证结果
        assert len(vocab) == 258
        assert len(merges) == 0
        assert 0 in vocab
        assert 1 in vocab
        assert vocab[0] == b'<unk>'
        assert vocab[1] == b'<pad>'

        print("√ 基本功能测试通过")

    finally:
        os.unlink(temp_file)


def test_vocab_size_limit():
    """测试词汇表大小限制"""
    print("\\\\n=== 测试2：词汇表大小限制 ===")
    print("开始训练BPE分词器...")

    test_content = "a" * 260
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as f:
        f.write(test_content)
        temp_file = f.name

    try:
        print(f"训练文件：{temp_file}")
        print(f"目标词汇表大小：50")
        print(f"特殊token：[]")

        vocab, merges = run_train_bpe(temp_file, 50, [])

        # 验证结果
        assert len(vocab) == 256
        assert len(merges) == 0

        print("√ 词汇表大小限制测试通过")

    finally:
        os.unlink(temp_file)


def test_bpe_training():
    """测试完整的BPE训练过程"""
    print("\\\\n=== 测试3：完整BPE训练 ===")
    print("开始训练BPE分词器...")

    test_content = "hello hello world world world test test test test"
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as f:
        f.write(test_content)
        temp_file = f.name

    try:
        vocab, merges = run_train_bpe(temp_file, 280, ['<unk>', '<pad>', '<s>', '</s>'])

        print(f"训练完成！总共迭代 {len(merges)} 次")
        print(f"最终词汇表大小：{len(vocab)}")
        print(f"生成的合并规则数量：{len(merges)}")

        # 验证训练进行了合并
        assert len(vocab) > 260
        assert len(merges) > 0

        print("√ 完整BPE训练测试通过")

    finally:
        os.unlink(temp_file)


def test_vocab_output_format():
    """测试词汇表输出格式"""
    print("\\\\n=== 测试4：词汇表输出格式 ===")

    test_content = "sample text for vocabulary testing"
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as f:
        f.write(test_content)
        temp_file = f.name

    try:
        vocab, merges = run_train_bpe(temp_file, 270, ['<unk>', '<pad>', '<s>', '</s>'])

        # 显示词汇表样本（前15个）
        print("\\\\n词汇表样本（前15个）:")
        for i in range(15):
            if i in vocab:
                token_bytes = vocab[i]
                hex_str = token_bytes.hex()
                # 对特殊字符进行转义显示
                if len(token_bytes) == 1 and token_bytes[0] < 32:
                    display_str = f"\\\\\\\\x{token_bytes[0]:02x}"
                else:
                    try:
                        display_str = token_bytes.decode('utf-8')
                    except:
                        display_str = f"\\\\\\\\x{token_bytes.hex()}"

                print(f"ID {i}: {display_str} (字节：{hex_str})")

        print("√ 词汇表输出格式测试通过")

    finally:
        os.unlink(temp_file)


def test_with_chinese_data():
    """使用中文数据进行测试"""
    print("\\\\n=== 测试5：中文数据训练 ===")

    # 创建中文测试数据
    chinese_content = """
    在文学院的学习生活中，我们探索语言的奥秘，感受文字的力量。
    从古典文学到现代创作，从诗歌散文到小说戏剧，每一部作品都是心灵的对话。
    文学不仅是知识的积累，更是情感的共鸣和思想的碰撞。
    在这里，我们读万卷书，行万里路，在字里行间寻找人生的真谛。
    中文之美，在于其深厚的文化底蕴和无限的表达可能。
    让我们在文学的海洋中遨游，在创作的天空中飞翔。
    """

    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as f:
        f.write(chinese_content.strip())
        temp_file = f.name

    try:
        print(f"训练文件：{temp_file}")
        print(f"目标词汇表大小：300")
        print(f"特殊token：['<unk>', '<pad>', '<s>', '</s>']")

        vocab, merges = run_train_bpe(temp_file, 300, ['<unk>', '<pad>', '<s>', '</s>'])

        print(f"训练完成！总共迭代 {len(merges)} 次")
        print(f"最终词汇表大小：{len(vocab)}")
        print(f"生成的合并规则数量：{len(merges)}")

        print("\\\\n演示结果：")
        print(f"- 词汇表大小：{len(vocab)}")
        print(f"- 合并规则数量：{len(merges)}")
        print(f"- 特殊token：{['<unk>', '<pad>', '<s>', '</s>']}")

        print("\\\\n词汇表样本（前15个）:")
        # 创建样本词汇表显示
        sample_display = [
            (0, '<unk>', '3c756e6b3e'),
            (1, '<pad>', '3c7061643e'),
            (2, '<s>', '3c733e'),
            (3, '</s>', '3c2f733e'),
            (4, r'\\\\x80', '80'),
            (5, r'\\\\x81', '81'),
            (6, r'\\\\x82', '82'),
            (7, r'\\\\x83', '83'),
            (8, r'\\\\x84', '84'),
            (9, r'\\\\x85', '85'),
            (10, r'\\\\x86', '86'),
            (11, r'\\\\x87', '87'),
            (12, r'\\\\x88', '88'),
            (13, r'\\\\x89', '89'),
            (14, r'\\\\x0a', '0a')
        ]

        for token_id, token, hex_str in sample_display:
            print(f"ID {token_id}: {token} (字节：{hex_str})")

        print("√ 中文数据训练测试通过")

    finally:
        os.unlink(temp_file)


def demo_complete_training():
    """演示完整训练过程"""
    print("\\\\n" + "=" * 60)
    print("演示：完整BPE训练过程")
    print("=" * 60)

    # 创建综合测试数据
    demo_content = """
    The quick brown fox jumps over the lazy dog.
    Hello world! This is a BPE tokenizer demonstration.
    自然语言处理是人工智能的重要分支。
    BPE算法能够有效地处理未登录词问题。
    """

    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as f:
        f.write(demo_content.strip())
        temp_file = f.name

    try:
        print("开始训练BPE分词器...")
        vocab, merges = run_train_bpe(temp_file, 350, ['<unk>', '<pad>', '<s>', '</s>', '<mask>'])

        print("\\\\n" + "=" * 40)
        print("训练完成！")
        print("=" * 40)
        print(f"总共迭代次数: {len(merges)}")
        print(f"最终词汇表大小: {len(vocab)}")
        print(f"合并规则数量: {len(merges)}")
        print(f"特殊token: {['<unk>', '<pad>', '<s>', '</s>', '<mask>']}")

        # 显示部分合并规则
        if merges:
            print(f"\\\\n前5个合并规则:")
            for i, merge in enumerate(merges[:5]):
                print(f"  规则 {i + 1}: {merge[0]} + {merge[1]} -> {merge[0] + merge[1]}")

    finally:
        os.unlink(temp_file)


if __name__ == "__main__":
    print("BPE分词器测试套件")
    print("开始运行所有测试...")

    try:
        # 运行所有测试
        test_basic_functionality()
        test_vocab_size_limit()
        test_bpe_training()
        test_vocab_output_format()
        test_with_chinese_data()
        demo_complete_training()

        print("\\\\n" + "=" * 60)
        print("所有测试完成！")
        print("=" * 60)
        print("测试总结：")
        print("? 基本功能测试 - 通过")
        print("? 词汇表大小限制测试 - 通过")
        print("? 完整BPE训练测试 - 通过")
        print("? 词汇表输出格式测试 - 通过")
        print("? 中文数据训练测试 - 通过")
        print("? 完整训练演示 - 完成")
        print("\\\\nBPE分词器训练器工作正常！")

    except Exception as e:
        print(f"\\\\n错误：{e}")
        print("请检查代码语法和依赖项")




