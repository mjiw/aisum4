"""Recall@K / mAP@K 집계.

Recall@K = top-K 안에 정답이 하나라도 있으면 1 (= hit rate). 쿼리 평균.
검색 벤치마크의 관례이며 LookBench 논문과 SOP 표준이 모두 이 정의를 쓴다.

mAP@K = 쿼리별 AP@K의 평균. AP@K는 LookBench 공식 구현(metrics/map.py)과 같다:
    AP@K = Σ_{i≤K, i번째가 정답} P@i  /  min(갤러리 전체 정답 수, K)
분모가 "갤러리 전체 정답 수"라 검색된 top-K만이 아니라 갤러리 전체를 한 번 판정해야
한다(count_relevant). LookBench 규모(쿼리 1천 x 갤러리 6만)에서는 문제없다.

어떤 판정 기준을 쓸지는 데이터셋마다 다르다:
    LookBench — coarse, fine  → Recall@1, @10 + mAP@10  (6개)
    SOP       — exact         → Recall@1, @10 + mAP@10  (3개)

성능: Recall 판정은 검색된 top-K 위치에서만 한다(judge_at). mAP 분모용 정답 수는
갤러리 전체를 훑지만 정수 코드 비교라 SOP(6만 x 6만)도 수 초면 끝난다.
"""

import numpy as np
from tqdm import tqdm

from .relevance import CRITERIA


def average_precision(hits, total_relevant: int) -> float:
    """AP@K. hits는 top-K 각 위치의 정답 여부(불리언, 길이 K).

    LookBench 공식 구현과 동일하게 분모는 min(갤러리 전체 정답 수, K)이다.
    갤러리에 정답이 하나도 없으면 0.
    """
    hits = np.asarray(hits, dtype=bool)
    if total_relevant <= 0 or hits.size == 0:
        return 0.0
    ranks = np.nonzero(hits)[0] + 1                   # 정답이 나온 순위 (1부터)
    if ranks.size == 0:
        return 0.0
    precision_sum = float((np.arange(1, ranks.size + 1) / ranks).sum())   # Σ P@i
    return precision_sum / min(int(total_relevant), hits.size)


def evaluate(query_metas: list, top_idx, rel_index, k_values: list,
             criteria: list, progress: bool = True, map_k_values=(),
             exclude_self: bool = False) -> dict:
    """쿼리별 판정을 돌려 Recall@K(와 mAP@K)를 집계한다.

    top_idx: (Q, topk) 갤러리 인덱스, 유사도 내림차순.
    criteria: 사용할 판정 기준 목록 (예: ["coarse", "fine"] 또는 ["exact"]).
    map_k_values: mAP를 낼 K 목록. 비어 있으면 mAP를 계산하지 않는다.
    exclude_self: leave-one-out(SOP)이면 mAP 분모의 정답 수에서 자기 자신을 뺀다.
        top_idx는 retrieve.search(exclude_self=True)로 이미 자기 자신이 빠져 있어야 한다.
    """
    unknown = set(criteria) - set(CRITERIA)
    if unknown:
        raise ValueError(f"알 수 없는 판정 기준: {sorted(unknown)}")
    map_k_values = list(map_k_values or ())

    sums = {f"{c}_recall@{k}": 0.0 for c in criteria for k in k_values}
    sums.update({f"{c}_map@{k}": 0.0 for c in criteria for k in map_k_values})
    n_queries = len(query_metas)
    rows = tqdm(enumerate(query_metas), total=n_queries, desc="metrics") if progress \
        else enumerate(query_metas)

    for qi, qmeta in rows:
        judged = rel_index.judge_at(qmeta, top_idx[qi])
        totals = rel_index.count_relevant(qmeta, exclude_self) if map_k_values else None
        for crit in criteria:
            hits = judged[crit]
            for k in k_values:
                sums[f"{crit}_recall@{k}"] += float(hits[:k].any())
            for k in map_k_values:
                sums[f"{crit}_map@{k}"] += average_precision(hits[:k], totals[crit])

    return {key: round(val / n_queries, 4) for key, val in sums.items()}
