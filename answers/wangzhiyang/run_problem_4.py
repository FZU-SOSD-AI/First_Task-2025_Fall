import cProfile
import pstats
import time
import tracemalloc
import os
from tokenizer import train_bpe

def run_problem_4():
    input_path = os.path.join("wangzhiyang", "TinyStoriesV2-GPT4-valid.txt")
    vocab_size = 5000
    special_tokens = ["<|endoftext|>"]

    print(f"Training BPE on {input_path} with vocab_size={vocab_size}...")

    # Start memory tracking
    tracemalloc.start()
    
    # Start timing
    start_time = time.time()
    
    # Start profiling
    profiler = cProfile.Profile()
    profiler.enable()

    # Run training
    try:
        vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    except Exception as e:
        print(f"Training failed: {e}")
        return

    # Stop profiling
    profiler.disable()
    
    # Stop timing
    end_time = time.time()
    
    # Stop memory tracking
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    execution_time = end_time - start_time
    peak_memory_mb = peak / (1024 * 1024)

    # Analyze longest token
    longest_token_id = -1
    longest_token_bytes = b""
    max_len = -1

    for token_id, token_bytes in vocab.items():
        if len(token_bytes) > max_len:
            max_len = len(token_bytes)
            longest_token_bytes = token_bytes
            longest_token_id = token_id

    # Write results to file
    with open("problem_4_results.txt", "w", encoding="utf-8") as f:
        f.write(f"Training completed in {execution_time:.2f} seconds.\n")
        f.write(f"Peak memory usage: {peak_memory_mb:.2f} MB\n")
        
        f.write(f"\nLongest token (ID: {longest_token_id}):\n")
        f.write(f"Length: {max_len} bytes\n")
        try:
            f.write(f"Content (decoded): {longest_token_bytes.decode('utf-8')}\n")
        except UnicodeDecodeError:
            f.write(f"Content (bytes): {longest_token_bytes}\n")

        f.write("\nTop 10 most time-consuming functions:\n")
        stats = pstats.Stats(profiler, stream=f).sort_stats('cumtime')
        stats.print_stats(10)

    print("Results saved to problem_4_results.txt")
    stats.dump_stats("problem_4_profile.prof")

if __name__ == "__main__":
    run_problem_4()
