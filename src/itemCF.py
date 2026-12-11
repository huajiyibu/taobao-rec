import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.nearest_neighbours import ItemItemRecommender
from pathlib import Path

DATA = Path("datas")
TOP_N = 50
K_NEIGHBORS = 100

pos = pd.read_parquet(DATA / "pos_feedback.parquet")
pos["item_idx"], item_uniques = pd.factorize(pos["item_id"])
pos["user_idx"], user_uniques = pd.factorize(pos["user_id"])
n_item, n_user = len(item_uniques), len(user_uniques)

# implicit 要 user × item 矩阵
R_user_item = sp.csr_matrix(
    (pos["score"].astype(np.float64),
     (pos["user_idx"].values, pos["item_idx"].values)),
    shape=(n_user, n_item),
)

model = ItemItemRecommender(K=K_NEIGHBORS)
model.fit(R_user_item)
print("相似度矩阵算完")


import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

DATA = Path("datas")
TOP_N = 50
BATCH_USERS = 100   # 每批用户数，内存不够调小

# ---- 假设上面已经跑完 ----
# pos, item_uniques, user_uniques, n_item, n_user, R_user_item, model 都在
S = model.similarity.tocsr()          # item × item
print("S shape:", S.shape, " nnz:", f"{S.nnz:,}")

# ---- 读 test ground truth ----
test = pd.read_parquet(DATA / "test.parquet")
gt = (
    test[test["behavior"].isin(["buy", "cart", "fav"])][["user_id", "item_id"]]
    .drop_duplicates()
)
user2idx = pd.Series(np.arange(n_user), index=user_uniques)
gt["user_idx"] = gt["user_id"].map(user2idx)
gt = gt.dropna(subset=["user_idx"]).copy()
gt["user_idx"] = gt["user_idx"].astype(int)

eval_users = gt["user_idx"].unique()
gt_group = gt.groupby("user_idx")["item_id"].agg(set)
print(f"评测用户数: {len(eval_users):,}  gt 对数: {len(gt):,}")

# ---- 批量召回 ----
R_csr = R_user_item.tocsr()            # user × item
preds = {}
for start in range(0, len(eval_users), BATCH_USERS):
    users_block = eval_users[start:start + BATCH_USERS]
    U_block = R_csr[users_block]                    # (B, n_item) 稀疏
    scores = (U_block @ S).toarray().astype(np.float32)   # (B, n_item) 稠密

    # 排除用户历史 item
    for i in range(len(users_block)):
        scores[i, U_block[i].indices] = -1.0

    k = min(TOP_N, n_item)
    idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    vals = np.take_along_axis(scores, idx, axis=1)

    for i, u in enumerate(users_block):
        valid = vals[i] > 0
        preds[int(u)] = idx[i][valid].tolist()

    if (start // BATCH_USERS) % 100 == 0:
        print(f"召回进度: {min(start+BATCH_USERS, len(eval_users)):,}/{len(eval_users):,}")

# ---- 评测 ----
recall_list, hit_list, all_pred = [], [], set()
for u in eval_users:
    u = int(u)
    truth = gt_group.get(u, set())
    if not truth:
        continue
    pred_idx = preds.get(u, [])
    pred_ids = set(item_uniques[pred_idx].tolist()) if pred_idx else set()
    hit = len(truth & pred_ids)
    recall_list.append(hit / len(truth))
    hit_list.append(1.0 if hit > 0 else 0.0)
    all_pred.update(pred_idx)

print("\n========== ItemCF 结果 ==========")
print(f"Recall@{TOP_N}:  {np.mean(recall_list):.4f}")
print(f"HitRate@{TOP_N}: {np.mean(hit_list):.4f}")
print(f"Coverage@{TOP_N}: {len(all_pred)/n_item:.4f}  ({len(all_pred):,}/{n_item:,})")
print("对比 Popularity: Recall=0.0055  HitRate=0.0140  Coverage≈0.000013")