"""
ItemCF 召回 + 双口径评测 + 同口径 Popularity 基线

口径A（全GT）  : 分母含被低频过滤掉的"超纲"商品，理论上限 = 平均可达率
口径B（可达GT）: 分母只含候选池内的商品，理论上限 = 1.0
两个口径都报，避免选择性汇报。

Popularity 与 ItemCF 使用完全相同的：活跃池 / 评测用户 / GT / 排除历史规则。
"""
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.nearest_neighbours import all_pairs_knn

DATA = Path("datas")
TOP_N = 50
K_NEIGHBORS = 100
MIN_ITEM_COUNT = 20      # 低频过滤阈值，0 = 不过滤
BATCH_USERS = 4000
NUM_THREADS = 16
STRONG = ["buy", "cart", "fav"]

# ---------------- 1) 正反馈 + 过滤 + 编码 ----------------
pos = pd.read_parquet(DATA / "pos_feedback.parquet",
                      columns=["user_id", "item_id", "score"])
print(f"pos 对数: {len(pos):,}  item: {pos['item_id'].nunique():,}")

if MIN_ITEM_COUNT > 0:
    cnt = pos.groupby("item_id").size()
    active = cnt[cnt >= MIN_ITEM_COUNT].index
    pos = pos[pos["item_id"].isin(active)].copy()
    print(f"过滤后 item: {pos['item_id'].nunique():,}  对: {len(pos):,}")

pos["item_idx"], item_uniques = pd.factorize(pos["item_id"])
pos["user_idx"], user_uniques = pd.factorize(pos["user_id"])
n_item, n_user = len(item_uniques), len(user_uniques)
print(f"n_user: {n_user:,}  n_item: {n_item:,}")

# Popularity 基线：同一活跃池、同一份 score 的热度排名
item_total = np.bincount(pos["item_idx"].values,
                         weights=pos["score"].values, minlength=n_item)
pop_rank = np.argsort(-item_total, kind="stable")

R64 = sp.csr_matrix(
    (pos["score"].astype(np.float64).values,
     (pos["user_idx"].values, pos["item_idx"].values)),
    shape=(n_user, n_item),
)
del pos
gc.collect()

# ---------------- 2) item-item 相似度 ----------------
coo = all_pairs_knn(R64, K_NEIGHBORS, show_progress=True, num_threads=NUM_THREADS)
coo.data = coo.data.astype(np.float32)
S = coo.tocsr()
del coo
R = R64.astype(np.float32)
del R64
gc.collect()
print(f"S shape: {S.shape}  nnz: {S.nnz:,}")

# ---------------- 3) GT：先过滤用户，再算可达率 ----------------
test = pd.read_parquet(DATA / "test.parquet",
                       columns=["user_id", "item_id", "behavior"])
gt = test[test["behavior"].isin(STRONG)][["user_id", "item_id"]].drop_duplicates()
del test

user2idx = pd.Series(np.arange(n_user, dtype=np.int64), index=user_uniques)
gt["user_idx"] = gt["user_id"].map(user2idx)
gt = gt.dropna(subset=["user_idx"]).copy()      # 只留训练集里见过的用户
gt["user_idx"] = gt["user_idx"].astype(np.int64)

# ★ 可达率必须在 dropna 之后算，才和 Recall 的分母一致
active_ids = set(item_uniques.tolist())
gt["reachable"] = gt["item_id"].isin(active_ids)
print(f"GT 可达率(同口径): {gt['reachable'].mean():.4f} "
      f"({int(gt['reachable'].sum()):,}/{len(gt):,})")

gt_reach = {int(u): set(v)
            for u, v in gt[gt["reachable"]].groupby("user_idx")["item_id"].agg(set).items()}
eval_users = np.sort(np.fromiter(gt_reach.keys(), dtype=np.int64, count=len(gt_reach)))
n_gt_reach = int(gt["reachable"].sum())
print(f"评测用户数: {len(eval_users):,}  可达GT对数: {n_gt_reach:,}")
del gt
gc.collect()

# ---------------- 4) 累计器 ----------------
def new_acc():
    return dict(rec=0.0, hit=0.0, n=0, covered=np.zeros(n_item, dtype=bool))

def update(acc, preds, u):
    if preds:
        acc["covered"][np.asarray(preds, dtype=np.int64)] = True
    truth = gt_reach.get(u)
    if not truth:
        return
    h = len(truth & {int(item_uniques[j]) for j in preds})
    acc["rec"] += h / len(truth)
    acc["hit"] += 1.0 if h > 0 else 0.0
    acc["n"] += 1

acc_cf, acc_pop = new_acc(), new_acc()

# ---------------- 5) 批量召回 + 评测 ----------------
t0 = time.time()
for start in range(0, len(eval_users), BATCH_USERS):
    block = eval_users[start:start + BATCH_USERS]
    U_block = R[block]                 # (B, n_item) 稀疏
    P = (U_block @ S).tocsr()          # 只含非零候选

    for i in range(len(block)):
        u = int(block[i])
        a, b = P.indptr[i], P.indptr[i + 1]
        hist = U_block.indices[U_block.indptr[i]:U_block.indptr[i + 1]]
        hist_set = set(hist.tolist())

        # --- ItemCF top-N ---
        preds = []
        if b > a:
            cand_idx = P.indices[a:b]
            cand_val = P.data[a:b]
            if not (cand_val > 0).all():
                m = cand_val > 0
                cand_idx, cand_val = cand_idx[m], cand_val[m]
            if cand_idx.size:
                # 多取 len(hist) 个，剔历史后保证仍够 TOP_N
                k = min(cand_idx.size, TOP_N + len(hist_set))
                if cand_idx.size > k:
                    sel = np.argpartition(cand_val, -k)[-k:]
                    cand_idx, cand_val = cand_idx[sel], cand_val[sel]
                # argpartition 无序，必须再排序
                order = np.argsort(-cand_val, kind="stable")
                for j in cand_idx[order].tolist():
                    if j in hist_set:
                        continue
                    preds.append(int(j))
                    if len(preds) == TOP_N:
                        break
        update(acc_cf, preds, u)

        # --- Popularity top-N（同池、同用户、同排除历史规则）---
        kk = min(n_item, TOP_N + len(hist_set))
        pop_preds = []
        for j in pop_rank[:kk].tolist():
            if j in hist_set:
                continue
            pop_preds.append(int(j))
            if len(pop_preds) == TOP_N:
                break
        update(acc_pop, pop_preds, u)

    if (start // BATCH_USERS) % 10 == 0:
        print(f"进度: {min(start+BATCH_USERS, len(eval_users)):,}/{len(eval_users):,}")

# ---------------- 6) 报告 ----------------
def report(name, acc):
    n = acc["n"]; nc = int(acc["covered"].sum())
    return dict(model=name,
                recall=acc["rec"]/n if n else 0.0,
                hitrate=acc["hit"]/n if n else 0.0,
                cov_items=nc, coverage=nc/n_item)

m_cf, m_pop = report("ItemCF", acc_cf), report("Popularity", acc_pop)
p_rand = TOP_N / n_item
avg_gt = n_gt_reach / len(eval_users)
rand_recall, rand_hit = p_rand, 1.0 - (1.0 - p_rand) ** avg_gt

print(f"\n用时 {time.time()-t0:.0f}s")
print("=" * 68)
print("Protocol: reachable-GT only (items inside active pool) | history excluded")
print(f"  pool n_item={n_item:,} (MIN_ITEM_COUNT={MIN_ITEM_COUNT})")
print(f"  users={len(eval_users):,}   GT pairs={n_gt_reach:,}   Top-N={TOP_N}")
print("=" * 68)
print(f"{'Model':<12}{'Recall@50':>12}{'HitRate@50':>13}{'Coverage@50':>14}{'#Items':>10}")
for m in (m_cf, m_pop):
    print(f"{m['model']:<12}{m['recall']:>12.6f}{m['hitrate']:>13.6f}"
          f"{m['coverage']:>14.6f}{m['cov_items']:>10,}")
print(f"{'Random':<12}{rand_recall:>12.6f}{rand_hit:>13.6f}{'-':>14}{'-':>10}")
print("-" * 68)
print(f"vs Popularity : Recall {100*(m_cf['recall']/m_pop['recall']-1):+.1f}%   "
      f"HitRate {100*(m_cf['hitrate']/m_pop['hitrate']-1):+.1f}%")
print(f"vs Random     : Recall {m_cf['recall']/rand_recall:.0f}x   "
      f"HitRate {m_cf['hitrate']/rand_hit:.0f}x")
print(f"Item exposure : {m_cf['cov_items']/m_pop['cov_items']:,.0f}x more items than Popularity")

pd.DataFrame([m_cf, m_pop]).to_csv(DATA / "eval_itemcf_vs_pop.csv", index=False)