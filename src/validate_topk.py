"""校验 top-50 选取：old(argpartition 直接取前 50) vs new(排序后取) vs exact(全候选排序)。

exact = 把所有非零候选按分数降序排、剔除历史 item、取前 50 —— 这就是 itemCF.py 原逻辑
（它先把历史项置 -1，再 argpartition 取 50，等价于在非历史项里取分数最高的 50 个）。

用法: python3 src/validate_topk.py [n_users] [S路径]
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA = "datas"
N_USERS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
S_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "S_k100.npz")
TOP_N = 50

S = sp.csr_matrix(sp.load_npz(S_PATH))
n_item = S.shape[1]
tag = "_f20" if "f20" in S_PATH else ""
pos = pd.read_parquet(os.path.join(DATA, "pos_feedback.parquet"),
                      columns=["user_id", "item_id", "score"])
item_uniques = np.load(os.path.join(DATA, f"item_uniques{tag}.npy"))
user_uniques = np.load(os.path.join(DATA, f"user_uniques{tag}.npy"))
n_user = len(user_uniques)

if tag:
    cnt = pos.groupby("item_id").size()
    pos = pos[pos["item_id"].isin(cnt[cnt >= 20].index)].copy()
    print(f"过滤后 item: {pos['item_id'].nunique():,}  对: {len(pos):,}")

i_idx = pd.Index(item_uniques).get_indexer(pos["item_id"].values)
u_idx = pd.Index(user_uniques).get_indexer(pos["user_id"].values)
keep = (i_idx >= 0) & (u_idx >= 0)
R = sp.csr_matrix(
    (pos["score"].astype(np.float32).values[keep], (u_idx[keep], i_idx[keep])),
    shape=(n_user, n_item),
)
R.sum_duplicates()
del pos

test = pd.read_parquet(os.path.join(DATA, "test.parquet"), columns=["user_id", "item_id", "behavior"])
gt = test[test["behavior"].isin(["buy", "cart", "fav"])][["user_id", "item_id"]].drop_duplicates()
u2i = pd.Series(np.arange(n_user, dtype=np.int64), index=user_uniques)
gt["user_idx"] = gt["user_id"].map(u2i)
gt = gt.dropna(subset=["user_idx"])
gt["user_idx"] = gt["user_idx"].astype(np.int64)
eval_users = gt["user_idx"].unique()[:N_USERS]
gt_map = {int(u): set(v) for u, v in gt.groupby("user_idx")["item_id"].agg(set).items()}

n_diff = 0
n_old_worse = 0
rec_old = rec_new = 0.0
hit_old = hit_new = 0.0
n = 0

U = R[eval_users]
P = (U @ S).tocsr()

for i in range(len(eval_users)):
    u = int(eval_users[i])
    a, b = P.indptr[i], P.indptr[i + 1]
    if b <= a:
        continue
    cand_idx = P.indices[a:b]
    cand_val = P.data[a:b]
    m = cand_val > 0
    cand_idx, cand_val = cand_idx[m], cand_val[m]
    if cand_idx.size == 0:
        continue
    hist = set(U.indices[U.indptr[i]:U.indptr[i + 1]].tolist())

    # exact：全候选按分数降序
    order = np.argsort(-cand_val, kind="stable")
    exact = [int(j) for j in cand_idx[order].tolist() if int(j) not in hist][:TOP_N]

    # new：先取 50+len(hist) 再排序
    k = min(cand_idx.size, TOP_N + len(hist))
    sel = np.argpartition(cand_val, -k)[-k:]
    ci, cv = cand_idx[sel], cand_val[sel]
    o = np.argsort(-cv, kind="stable")
    new = []
    for j in ci[o].tolist():
        if int(j) in hist:
            continue
        new.append(int(j))
        if len(new) == TOP_N:
            break

    # old：argpartition 后按任意顺序取前 50
    old_idx = cand_idx[np.argpartition(cand_val, -k)[-k:]]
    old = []
    for j in old_idx.tolist():
        if int(j) in hist:
            continue
        old.append(int(j))
        if len(old) == TOP_N:
            break

    if set(new) != set(exact):
        n_diff += 1
    if set(old) != set(exact):
        n_old_worse += 1

    truth = gt_map.get(u, set())
    if truth:
        n += 1
        for name, pred in (("old", old), ("new", new)):
            ids = {int(item_uniques[j]) for j in pred}
            h = len(truth & ids)
            if name == "old":
                rec_old += h / len(truth)
                hit_old += 1.0 if h else 0.0
            else:
                rec_new += h / len(truth)
                hit_new += 1.0 if h else 0.0

print(f"\n样本用户: {len(eval_users)}  有 gt 的: {n}")
print(f"new 与 exact 不一致的用户数: {n_diff}  (应为 0)")
print(f"old 与 exact 预测集合不一致的用户数: {n_old_worse}  "
      f"({100*n_old_worse/max(len(eval_users),1):.1f}%)")
print(f"old  Recall@{TOP_N}={rec_old/n:.4f}  HitRate={hit_old/n:.4f}")
print(f"new  Recall@{TOP_N}={rec_new/n:.4f}  HitRate={hit_new/n:.4f}")
print(f"exact 口径即原 itemCF.py 的语义")
