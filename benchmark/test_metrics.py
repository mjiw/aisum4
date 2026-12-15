"""relevance / metrics 회귀 테스트.

이 두 모듈은 팀 공통이라 수정 시 반드시 이 테스트를 통과해야 한다.
    pytest benchmark/test_metrics.py
"""

import numpy as np
import pytest

from benchmark.metrics import average_precision, evaluate
from benchmark.relevance import RelevanceIndex

GALLERY = [
    {"item_id": "A", "category": "dress", "attrs": ["floral", "long"]},  # 쿼리와 동일 상품
    {"item_id": "B", "category": "dress", "attrs": ["floral", "long"]},  # 속성 완전 일치
    {"item_id": "C", "category": "dress", "attrs": ["floral"]},          # 부분 일치
    {"item_id": "D", "category": "dress", "attrs": ["striped"]},         # 카테고리만 일치
    {"item_id": "E", "category": "shoes", "attrs": ["floral", "long"]},  # 카테고리 불일치
]
QUERY = {"item_id": "A", "category": "dress", "attrs": ["floral", "long"]}


def test_judge_exact_mode():
    judged = RelevanceIndex(GALLERY, fine_mode="exact").judge(QUERY)
    assert judged["exact"].tolist() == [True, False, False, False, False]
    assert judged["coarse"].tolist() == [True, True, True, True, False]
    assert judged["fine"].tolist() == [True, True, False, False, False]


def test_judge_subset_mode():
    # C는 쿼리 속성(floral, long) 중 long이 없으므로 subset에서도 오답
    judged = RelevanceIndex(GALLERY, fine_mode="subset").judge(QUERY)
    assert judged["fine"].tolist() == [True, True, False, False, False]


def test_subset_allows_extra_attributes():
    """subset은 갤러리에 속성이 더 있어도 정답, exact는 오답."""
    g = [{"item_id": "X", "category": "dress", "attrs": ["floral", "long", "silk"]}]
    assert RelevanceIndex(g, fine_mode="subset").judge(QUERY)["fine"].tolist() == [True]
    assert RelevanceIndex(g, fine_mode="exact").judge(QUERY)["fine"].tolist() == [False]


def test_judge_rejects_bad_fine_mode():
    with pytest.raises(ValueError):
        RelevanceIndex(GALLERY, fine_mode="nonsense")


def test_query_without_attributes():
    """속성이 없는 쿼리(SOP)는 fine이 coarse로 퇴화해야 한다 (0으로 죽으면 안 됨)."""
    idx = RelevanceIndex(GALLERY)
    judged = idx.judge({"item_id": "Z", "category": "dress", "attrs": []})
    assert judged["fine"].tolist() == judged["coarse"].tolist()


def test_unknown_category_and_item():
    idx = RelevanceIndex(GALLERY)
    judged = idx.judge({"item_id": "ZZZ", "category": "hat", "attrs": ["floral"]})
    assert not judged["coarse"].any()
    assert not judged["exact"].any()


def test_judge_at_matches_full_judge():
    """top-K 위치만 판정한 결과가 전체 판정을 인덱싱한 것과 같아야 한다."""
    idx = RelevanceIndex(GALLERY)
    full = idx.judge(QUERY)
    rows = np.array([4, 2, 0, 3])
    part = idx.judge_at(QUERY, rows)
    for crit in ("exact", "coarse", "fine"):
        np.testing.assert_array_equal(part[crit], np.asarray(full[crit])[rows],
                                      err_msg=f"{crit} 불일치")


# --- Recall@K 집계 ---

@pytest.fixture
def index():
    return RelevanceIndex(GALLERY, fine_mode="exact")


def test_perfect_ranking(index):
    got = evaluate([QUERY], np.array([[0, 1, 2, 3, 4]]), index, [1, 10],
                   ["coarse", "fine"], progress=False)
    assert got == {"coarse_recall@1": 1.0, "coarse_recall@10": 1.0,
                   "fine_recall@1": 1.0, "fine_recall@10": 1.0}


def test_worst_ranking(index):
    got = evaluate([QUERY], np.array([[4, 3, 2, 1, 0]]), index, [1, 10],
                   ["coarse", "fine"], progress=False)
    assert got["fine_recall@1"] == 0.0      # 1위가 카테고리부터 다름
    assert got["coarse_recall@1"] == 0.0
    assert got["fine_recall@10"] == 1.0     # top-10을 다 훑으면 정답이 들어옴


def test_only_requested_criteria_are_returned(index):
    got = evaluate([QUERY], np.array([[0, 1]]), index, [1], ["exact"], progress=False)
    assert set(got) == {"exact_recall@1"}


def test_rejects_unknown_criterion(index):
    with pytest.raises(ValueError, match="알 수 없는 판정 기준"):
        evaluate([QUERY], np.array([[0]]), index, [1], ["nonsense"], progress=False)


def test_recall_at_k_is_hit_rate_not_precision(index):
    """top-2에 정답이 1개뿐이어도 Recall@2는 1이어야 한다 (hit rate)."""
    got = evaluate([QUERY], np.array([[4, 0]]), index, [2], ["exact"], progress=False)
    assert got["exact_recall@2"] == 1.0


def test_averages_over_queries(index):
    """쿼리 2개 중 1개만 맞으면 0.5."""
    q2 = {"item_id": "E", "category": "shoes", "attrs": ["floral", "long"]}
    got = evaluate([QUERY, q2], np.array([[0, 1], [0, 1]]), index, [1],
                   ["exact"], progress=False)
    assert got["exact_recall@1"] == 0.5


# --- mAP@K 집계 (LookBench 공식 구현 metrics/map.py와 동일한 정의) ---

def test_count_relevant(index):
    assert index.count_relevant(QUERY) == {"exact": 1, "coarse": 4, "fine": 2}


def test_map_not_computed_by_default(index):
    got = evaluate([QUERY], np.array([[0, 1]]), index, [1], ["fine"], progress=False)
    assert set(got) == {"fine_recall@1"}


def test_average_precision_formula():
    # 정답 순위 2, 4 → P@2 = 1/2, P@4 = 2/4 → 합 1.0 / min(총 정답 2, K=5) = 0.5
    assert average_precision([False, True, False, True, False], 2) == pytest.approx(0.5)
    # 분모는 min(총 정답 수, K): 총 정답 4개 > K=2면 K로 나눈다
    assert average_precision([True, True], 4) == pytest.approx(1.0)
    # 총 정답 수가 K보다 적으면 총 정답 수로 나눈다: (1/4 + 2/5) / 2
    assert average_precision([False, False, False, True, True], 2) == pytest.approx(0.325)
    assert average_precision([False, False], 3) == 0.0
    assert average_precision([True], 0) == 0.0          # 갤러리에 정답이 없음


def test_map_perfect_ranking(index):
    got = evaluate([QUERY], np.array([[0, 1, 2, 3, 4]]), index, [1],
                   ["coarse", "fine"], progress=False, map_k_values=[10])
    assert got["fine_map@10"] == 1.0
    assert got["coarse_map@10"] == 1.0


def test_map_partial_ranking(index):
    # fine 정답(A, B)이 2위, 4위 → 0.5. coarse 정답(A~D)이 2~5위 → (1/2+2/3+3/4+4/5)/4
    got = evaluate([QUERY], np.array([[4, 0, 3, 1, 2]]), index, [1],
                   ["coarse", "fine"], progress=False, map_k_values=[5])
    assert got["fine_map@5"] == pytest.approx(0.5)
    assert got["coarse_map@5"] == pytest.approx(round((1/2 + 2/3 + 3/4 + 4/5) / 4, 4))


def test_count_relevant_exclude_self(index):
    """leave-one-out(SOP)에서는 자기 자신을 뺀다. 0 아래로는 내려가지 않는다."""
    assert index.count_relevant(QUERY, exclude_self=True) == {"exact": 0, "coarse": 3, "fine": 1}


def test_map_leave_one_out():
    """SOP 프로토콜: 쿼리=갤러리. 같은 상품 사진이 자기 포함 3장이면 정답 수는 2."""
    g = [{"item_id": "P", "category": "c", "attrs": []},
         {"item_id": "P", "category": "c", "attrs": []},
         {"item_id": "P", "category": "c", "attrs": []},
         {"item_id": "Q", "category": "c", "attrs": []}]
    idx = RelevanceIndex(g)
    # 0번 쿼리, 자기 자신은 이미 빠진 랭킹 [3, 1, 2] → 정답 순위 2, 3 → (1/2 + 2/3) / min(2, 3)
    got = evaluate([g[0]], np.array([[3, 1, 2]]), idx, [1], ["exact"], progress=False,
                   map_k_values=[3], exclude_self=True)
    assert got["exact_map@3"] == pytest.approx(round((1/2 + 2/3) / 2, 4))
    # 자기 자신을 빼지 않으면 분모가 3이 되어 값이 작아진다
    got = evaluate([g[0]], np.array([[3, 1, 2]]), idx, [1], ["exact"], progress=False,
                   map_k_values=[3], exclude_self=False)
    assert got["exact_map@3"] == pytest.approx(round((1/2 + 2/3) / 3, 4))


def test_map_no_relevant_in_gallery(index):
    got = evaluate([{"item_id": "Z", "category": "hat", "attrs": ["floral"]}],
                   np.array([[0, 1, 2]]), index, [1], ["coarse"], progress=False,
                   map_k_values=[3])
    assert got["coarse_map@3"] == 0.0
