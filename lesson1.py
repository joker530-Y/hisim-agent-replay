"""第一课：同一条 Weka 轨迹里，前两段输入究竟有多少开头相同？"""

import json
from pathlib import Path


def shared_blocks(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def main():
    data = (Path(__file__).parent / "research" / "weka.part").read_text(encoding="utf8")
    # 文件只是公开 JSONL 的前 2 MiB，不能把它当作完整会话读取。
    pos = data.index("[", data.index('"requests"')) + 1
    decoder = json.JSONDecoder()
    rows = []
    for number in range(1, 11):
        row, pos = decoder.raw_decode(data, pos)
        assert row["in"] == 64 * len(row["hash_ids"])
        previous = rows[-1] if rows else None
        common = shared_blocks(previous["hash_ids"], row["hash_ids"]) if previous else 0
        overlap = previous and row["t"] < previous["t"] + previous["api_time"]
        print(f"请求 {number:2}  输入 {row['in']:6}  与上条共享开头 {common * 64:6} tokens",
              "时间重叠" if overlap else "")
        rows.append(row)
        pos += 1  # 本样本以逗号分隔，逗号后无空格
    print("共享开头只说明可复用的机会。实际命中还取决于缓存容量、调度和驱逐。")


if __name__ == "__main__":
    assert shared_blocks([1, 2, 3], [1, 4, 3]) == 1
    assert shared_blocks([], [1]) == 0
    main()
