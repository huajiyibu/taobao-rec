import gc
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.nearest_neighbours import all_pairs_knn
from pathlib import Path

DATA = Path("datas")
TOP_N = 50
K_NEIGHBORS = 100
MIN_ITEM_COUNT = 20     # 低频 item 过滤阈值，0 = 不过滤
BATCH_USERS = 4000      # 每批用户数
NUM_THREADS = 16

# ---------------- 1) 正反馈 ----------------
pos = pd.read_parquet(DATA / "pos_feedback.parquet", columns=["user_id", "item_id", "score"])
print(f"pos 对数: {len(pos):,}  item: {pos['item_id'].nunique():,}")

if MIN_ITEM_COUNT > 0:
    item_count = pos.groupby("item_id").size()
    active = item_count[item_count >= MIN_ITEM_COUNT].index
    pos = pos[pos["item_id"].isin(active)].copy()
    print(f"过滤后 item: {pos['item_id'].nunique():,}  对: {len(pos):,}")

pos["item_idx"], item_uniques = pd.factorize(pos["item_id"])
pos["user_idx"], user_uniques = pd.factorize(pos["user_id"])
n_item, n_user = len(item_uniques), len(user_uniques)
print(f"n_user: {n_user:,}  n_item: {n_item:,}")

# implicit 要 user × item 矩阵
R_user_item = sp.csr_matrix(
    (pos["score"].astype(np.float64).values,
     (pos["user_idx"].values, pos["item_idx"].values)),
    shape=(n_user, n_item),
)
del pos
gc.collect()

# ---------------- 2) item-item 相似度 ----------------
# ItemItemRecommender(K).fit() 内部就是 all_pairs_knn()，这里直接调，
# 省掉一次 COO->CSR 的 float64 双份拷贝（370 万 item 时那一步会顶穿 16GB 上限）。
coo = all_pairs_knn(R_user_item, K_NEIGHBORS, show_progress=True, num_threads=NUM_THREADS)
coo.data = coo.data.astype(np.float32)
S = coo.tocsr()          # item × item
del coo
R = R_user_item.astype(np.float32)
del R_user_item
gc.collect()
print("相似度矩阵算完")
print("S shape:", S.shape, " nnz:", f"{S.nnz:,}")

# ---------------- 3) 读 test ground truth ----------------
test = pd.read_parquet(DATA / "test.parquet", columns=["user_id", "item_id", "behavior"])
gt = (
    test[test["behavior"].isin(["buy", "cart", "fav"])][["user_id", "item_id"]]
    .drop_duplicates()
)
user2idx = pd.Series(np.arange(n_user, dtype=np.int64), index=user_uniques)
gt["user_idx"] = gt["user_id"].map(user2idx)
gt = gt.dropna(subset=["user_idx"]).copy()
gt["user_idx"] = gt["user_idx"].astype(np.int64)

eval_users = gt["user_idx"].unique()
gt_group = {int(u): set(v) for u, v in gt.groupby("user_idx")["item_id"].agg(set).items()}
n_gt = len(gt)
print(f"评测用户数: {len(eval_users):,}  gt 对数: {n_gt:,}")
del test, gt

# ---------------- 4) 批量召回 + 评测 ----------------
# 分数为 0 的 item 进不了 top-50（下面只保留正分），所以按稀疏打分就够，
# 不必把每批用户展开成 (B, n_item) 的稠密矩阵。
covered = np.zeros(n_item, dtype=bool)
recall_sum, hit_sum, n_eval = 0.0, 0.0, 0
t0 = time.time()

for start in range(0, len(eval_users), BATCH_USERS):
    users_block = eval_users[start:start + BATCH_USERS]
    U_block = R[users_block]                    # (B, n_item) 稀疏
    P = (U_block @ S).tocsr()                   # 只含非零候选

    for i in range(len(users_block)):
        a, b = P.indptr[i], P.indptr[i + 1]
        hist = U_block.indices[U_block.indptr[i]:U_block.indptr[i + 1]]
        hist_set = set(hist.tolist())
        preds = []

        if b > a:
            cand_idx = P.indices[a:b]
            cand_val = P.data[a:b]
            if not (cand_val > 0).all():
                m = cand_val > 0
                cand_idx, cand_val = cand_idx[m], cand_val[m]

            if cand_idx.size:
                # 排除历史 item：历史至多 len(hist) 个，取 TOP_N+len(hist) 个最高分候选，
                # 去掉历史后至少还剩 TOP_N 个，其中必有真正的 top-N。
                # 注意 argpartition 只保证"选出最大的 k 个"、不保证有序，必须再排序。
                k = min(cand_idx.size, TOP_N + len(hist_set))
                if cand_idx.size > k:
                    sel = np.argpartition(cand_val, -k)[-k:]
                    cand_idx, cand_val = cand_idx[sel], cand_val[sel]
                order = np.argsort(-cand_val, kind="stable")
                for j in cand_idx[order].tolist():
                    if j in hist_set:
                        continue
                    preds.append(j)
                    if len(preds) == TOP_N:
                        break

        if preds:
            covered[np.asarray(preds, dtype=np.int64)] = True

        truth = gt_group.get(int(users_block[i]))
        if not truth:
            continue
        n_eval += 1
        hit = 0
        for j in preds:
            if int(item_uniques[j]) in truth:
                hit += 1
        recall_sum += hit / len(truth)
        hit_sum += 1.0 if hit > 0 else 0.0

    if (start // BATCH_USERS) % 10 == 0:
        print(f"召回进度: {min(start + BATCH_USERS, len(eval_users)):,}/{len(eval_users):,}")

n_cov = int(covered.sum())
print(f"\n用时 {time.time()-t0:.0f}s")
print("\n========== ItemCF 结果 ==========")
print(f"Recall@{TOP_N}:  {recall_sum / n_eval:.4f}")
print(f"HitRate@{TOP_N}: {hit_sum / n_eval:.4f}")
print(f"Coverage@{TOP_N}: {n_cov / n_item:.6f}  ({n_cov:,}/{n_item:,})")
print(f"评测用户数: {n_eval:,}  gt 对数: {n_gt:,}")
print("对比 Popularity: Recall=0.0055  HitRate=0.0140  Coverage≈0.000013")
