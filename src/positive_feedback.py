import numpy as np
import pandas as pd

train = pd.read_parquet("datas/train.parquet")

weights = {"pv": 0.1, "fav": 0.5, "cart": 0.5, "buy": 3.0}

# 1) 每个 (user, item, behavior) 的次数
cnt = (
    train.groupby(["user_id", "item_id", "behavior"])
    .size()
    .reset_index(name="n")
)

# 2) log1p 压缩次数，再乘权重
cnt["w"] = cnt["behavior"].map(weights) * np.log1p(cnt["n"])

# 3) 同一 (user, item) 的多种行为加权求和
pos = (
    cnt.groupby(["user_id", "item_id"], as_index=False)["w"]
    .sum()
    .rename(columns={"w": "score"})
)

# pos 是加总后、还没 clip 的 (user,item,score)
q = pos["score"].quantile([0.5, 0.9, 0.95, 0.99, 0.999, 1.0])
print("分位数:\n", q)

for c in [5, 8, 10, 15, 20]:
    n = (pos["score"] > c).sum()
    print(f"cap={c}: 被砍 {n:,} 对 ({100*n/len(pos):.4f}%)")
# 4) 单对截断：防止极端用户把某个 item 刷爆
cap = 3.0
pos["score"] = pos["score"].clip(upper=cap)

print(pos.head())
print("user-item 对数:", len(pos))
print("score 分位:", pos["score"].quantile([0.5, 0.9, 0.99, 1.0]).to_dict())

pos.to_parquet("datas/pos_feedback.parquet", index=False)