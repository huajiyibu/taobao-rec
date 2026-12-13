import pandas as pd
from pathlib import Path

DATA = Path("datas")
K = 50

# 1) item 热度：train 期间加权 score 总和
pos = pd.read_parquet(DATA / "pos_feedback.parquet")
item_score = (
    pos.groupby("item_id", as_index=False)["score"]
    .sum()
    .sort_values("score", ascending=False)
)
topk = item_score.head(K)["item_id"].tolist()
topk_set = set(topk)
print("Top-10 热门 item:", topk[:10])
print("Top-50 score 范围:", item_score.head(K)["score"].min(), "~", item_score.head(K)["score"].max())

# 2) ground truth：test 日的 buy/cart/fav（不用 pv）
test = pd.read_parquet(DATA / "test.parquet")
gt = (
    test[test["behavior"].isin(["buy", "cart", "fav"])][["user_id", "item_id"]]
    .drop_duplicates()
)

# 3) 只评测 train 中出现过的用户（冷启动用户不计入召回指标）
train_users = set(pos["user_id"].unique())
gt = gt[gt["user_id"].isin(train_users)].copy()
print("评测用户数:", gt["user_id"].nunique(), " 评测 gt 对数:", len(gt))

# 4) 向量化评测
gt["hit"] = gt["item_id"].isin(topk_set)
user_stat = gt.groupby("user_id")["hit"].agg(["size", "sum"])
user_stat.columns = ["n_gt", "n_hit"]

recall = (user_stat["n_hit"] / user_stat["n_gt"]).mean()
hitrate = (user_stat["n_hit"] > 0).mean()
print(f"Recall@{K}:  {recall:.4f}")
print(f"HitRate@{K}: {hitrate:.4f}")

# 5) 覆盖率：Top-50 只覆盖 50 个商品
all_items = set(pos["item_id"].unique()) | set(test["item_id"].unique())
print(f"Coverage@{K}: {len(topk_set) / len(all_items):.6f} ({len(topk_set)}/{len(all_items)})")

# 6) 保存 Top-50，供后续对比
pd.DataFrame({"rank": range(1, K + 1), "item_id": topk}).to_parquet(
    DATA / "pop_top50.parquet", index=False
)