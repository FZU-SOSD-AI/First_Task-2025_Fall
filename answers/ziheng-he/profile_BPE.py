import cProfile
import pstats
from bpe import train_bpe

def main():
    # 使用相同的数据集和参数
    INPUT_PATH = "TinyStoriesV2-GPT4-valid.txt"
    VOCAB_SIZE = 5000
    SPECIAL_TOKENS = ["<|endoftext|>"]

    # 运行训练
    train_bpe(INPUT_PATH, VOCAB_SIZE, SPECIAL_TOKENS)

if __name__ == "__main__":
    # 创建 Profiler 对象
    profiler = cProfile.Profile()

    print("开始性能分析...")
    profiler.enable()  # 开始记录
    main()
    profiler.disable()  # 停止记录

    print("\n性能分析结果:")
    print("-" * 30)

    # 格式化输出统计信息
    # sort_stats('tottime') 表示按函数内部实际运行时间排序
    # tottime: 函数本身运行时间（不包括调用子函数的时间）
    # cumtime: 函数及其所有子函数的累积运行时间
    stats = pstats.Stats(profiler).sort_stats('tottime')
    stats.print_stats(30)