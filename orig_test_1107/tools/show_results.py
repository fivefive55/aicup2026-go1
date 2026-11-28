"""把 experiments/results.csv 印成一張表：每列一個 (實驗, epoch)，每欄一種比對方式的本機分數。

    python tools/show_results.py experiments/results.csv
"""
import sys

import pandas as pd

METHODS = ["l2", "l2+sk", "cos", "cos+sk"]


def main():
    df = pd.read_csv(sys.argv[1], dtype={"exp": str})
    table = df.pivot_table(index=["exp", "epoch"], columns="method", values="score").reindex(columns=METHODS)
    top1 = df[df["method"] == "l2"].set_index(["exp", "epoch"])["top1"]
    table["top1(l2)"] = top1
    pd.set_option("display.width", 200)
    print(table.round(4).to_string())
    best = df.loc[df["score"].idxmax()]
    print(f"\n最高：{best['exp']} epoch {best['epoch']} {best['method']}  score={best['score']:.4f}"
          "（l2 = 官方做法；+sk = Sinkhorn 重排序；cos = 平均後重新 normalize）")


if __name__ == "__main__":
    main()
