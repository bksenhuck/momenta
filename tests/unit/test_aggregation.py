from __future__ import annotations

import pytest

import factories as f
from momenta.aggregation import AggregationConfig, Consolidator, MomentRanker
from momenta.core.models import Criterion, CriterionStatus, ReplayEvidence

T, S, E, R = Criterion.TIMESTAMPS, Criterion.SEMANTIC, Criterion.ENGAGEMENT, Criterion.REPLAY


def test_overlapping_signals_reinforce_single_moment() -> None:
    results = [
        f.result(T, [f.candidate(T, 100, 150, 0.9)]),
        f.result(S, [f.candidate(S, 95, 160, 0.8)]),
        f.result(E, [f.candidate(E, 100, 150, 0.7)]),
        f.result(R, [f.candidate(R, 90, 180, 1.0)]),
    ]
    moments = MomentRanker(AggregationConfig()).rank(f.video(), results)
    assert len(moments) == 1
    m = moments[0]
    assert set(m.criteria_present) == {T, S, E, R}
    assert m.final_score == pytest.approx(0.35 * 0.9 + 0.25 * 0.8 + 0.2 * 0.7 + 0.2 * 1.0)
    assert len(m.sources) == 4


def test_final_interval_uses_most_precise_criterion() -> None:
    results = [
        f.result(T, [f.candidate(T, 100, 145)]),
        f.result(  # coarse replay bin, peak inside the cited excerpt
            R,
            [
                f.candidate(R, 60, 240).model_copy(
                    update={
                        "evidence": ReplayEvidence(
                            peak_intensity=0.9, mean_intensity=0.5, peak_second=120, baseline=0.1
                        )
                    }
                )
            ],
        ),
    ]
    m = MomentRanker(AggregationConfig()).rank(f.video(), results)[0]
    assert (m.interval.start, m.interval.end) == (99, 146)  # 1 s of padding each side


def test_distant_candidates_remain_separate() -> None:
    results = [f.result(T, [f.candidate(T, 100, 140, 0.9), f.candidate(T, 1000, 1040, 0.5)])]
    moments = MomentRanker(AggregationConfig()).rank(f.video(), results)
    assert [m.rank for m in moments] == [1, 2]
    assert moments[0].interval.start == 99  # 100 - 1 s padding


def test_unavailable_criterion_is_none_not_zero() -> None:
    results = [
        f.result(T, [f.candidate(T, 100, 140, 1.0)]),
        f.result(S, status=CriterionStatus.UNAVAILABLE),
        f.result(E, []),
        f.result(R, status=CriterionStatus.DISABLED),
    ]
    m = MomentRanker(AggregationConfig()).rank(f.video(), results)[0]
    assert m.criterion_scores[S] is None and m.criterion_scores[R] is None
    assert m.criterion_scores[E] == 0.0
    assert m.final_score == pytest.approx(0.35 / 0.55)
    assert "Unavailable" in m.justification


def test_topic_check_blocks_merging_different_subjects() -> None:
    transcript = f.transcript([(100, 140, "futebol copa final"), (150, 190, "receita de bolo")])
    cfg = AggregationConfig(merge_gap_seconds=20, topic_split_similarity=0.5)
    cands = [f.candidate(T, 100, 140), f.candidate(T, 150, 190)]

    def sim(a: str, b: str) -> float:
        return 1.0 if a.split(maxsplit=1)[0] == b.split(maxsplit=1)[0] else 0.0

    assert len(Consolidator(cfg, transcript, sim).group(cands)) == 2
    assert len(Consolidator(cfg, transcript, None).group(cands)) == 1


def test_max_duration_prevents_chain_merging() -> None:
    cands = [f.candidate(T, i * 50, i * 50 + 45) for i in range(10)]
    groups = Consolidator(AggregationConfig(max_moment_seconds=120)).group(cands)
    assert all(g.span.duration <= 120 for g in groups)
    assert len(groups) > 1


def test_short_interval_extended_and_snapped_to_segments() -> None:
    transcript = f.transcript([(90, 104, "a"), (104, 118, "b"), (118, 135, "c")])
    cfg = AggregationConfig(min_moment_seconds=30)
    c = Consolidator(cfg, transcript)
    group = c.group([f.candidate(T, 100, 110)])[0]
    iv = c.final_interval(group, 3600)
    assert iv.duration >= 30
    assert iv.start in (89, 103) and iv.end in (119, 136)  # snapped, then 1 s padding


def test_top_k_and_ranking_order() -> None:
    cands = [f.candidate(T, i * 500, i * 500 + 40, score=i / 10) for i in range(1, 8)]
    moments = MomentRanker(AggregationConfig(top_k=3)).rank(
        f.video(duration=5000), [f.result(T, cands)]
    )
    assert len(moments) == 3
    assert [m.final_score for m in moments] == sorted(
        [m.final_score for m in moments], reverse=True
    )
    assert moments[0].url.endswith(f"&t={int(moments[0].interval.start)}s")


def test_comment_stats_from_related_comments() -> None:
    c1, c2 = f.comment("a", "x", likes=3, reply_count=2), f.comment("b", "y", likes=4)
    cand = f.candidate(T, 100, 140, comment_ids=(c1.id, c2.id))
    m = MomentRanker(AggregationConfig()).rank(
        f.video(), [f.result(T, [cand])], comments=f.collection([c1, c2])
    )[0]
    assert (m.comment_count, m.unique_authors, m.total_likes, m.total_replies) == (2, 2, 7, 2)


def test_empty_results() -> None:
    assert MomentRanker(AggregationConfig()).rank(f.video(), []) == []


def test_group_anchors_on_strongest_candidate_instead_of_union() -> None:
    cfg = AggregationConfig(merge_gap_seconds=20, topic_split_similarity=None)
    results = [f.result(T, [f.candidate(T, 100, 150, 0.4), f.candidate(T, 160, 210, 0.9)])]
    moments = MomentRanker(cfg).rank(f.video(), results)
    assert len(moments) == 1
    assert (moments[0].interval.start, moments[0].interval.end) == (159, 211)  # 1 s padding


def test_title_comes_from_most_liked_descriptive_comment() -> None:
    nav = f.comment("O vídeo começa aos 1:40", likes=500)
    short = f.comment("1:45 kkkkkkk", likes=300)
    good = f.comment("1:42 o repórter perguntando se achou mulher no quarto", likes=50)
    coll = f.collection([nav, short, good])
    cand = f.candidate(T, 100, 150, 0.9, comment_ids=(nav.id, short.id, good.id))
    m = MomentRanker(AggregationConfig()).rank(f.video(), [f.result(T, [cand])], comments=coll)[0]
    assert m.title == "“O repórter perguntando se achou mulher no quarto”"


def test_title_falls_back_without_comments() -> None:
    transcript = f.transcript([(100, 150, "um dois três quatro")])
    m = MomentRanker(AggregationConfig()).rank(
        f.video(), [f.result(T, [f.candidate(T, 100, 150)])], transcript=transcript
    )[0]
    assert m.title.startswith("um dois")


def test_title_skips_comment_citing_another_part_of_video() -> None:
    elsewhere = f.comment("24:01 é o Walace fazendo Uber e ninguém percebeu", likes=99)
    here = f.comment("o padre falando de crisma foi demais", likes=5)
    coll = f.collection([elsewhere, here])
    cand = f.candidate(S, 2700, 2760, 0.9, comment_ids=(elsewhere.id, here.id))
    m = MomentRanker(AggregationConfig()).rank(f.video(), [f.result(S, [cand])], comments=coll)[0]
    assert m.title == "“O padre falando de crisma foi demais”"


def test_title_skips_episode_index_comments() -> None:
    index = f.comment("1:40 Alcione - 5:12 Xororó - 9:30 Ana Maria - 12:00 Faustão", likes=900)
    here = f.comment("1:42 o padre falando de crisma foi demais", likes=5)
    coll = f.collection([index, here])
    cand = f.candidate(T, 100, 150, 0.9, comment_ids=(index.id, here.id))
    m = MomentRanker(AggregationConfig()).rank(f.video(), [f.result(T, [cand])], comments=coll)[0]
    assert m.title == "“O padre falando de crisma foi demais”"


def test_interval_includes_replay_peak_of_the_moment() -> None:
    # timestamps at 21:17 (anchor) + replay region 22:28-24:43 peaking at 23:53
    ts = f.candidate(T, 1276, 1345, 0.8)
    rp = f.candidate(R, 1348, 1483, 0.7).model_copy(
        update={
            "evidence": ReplayEvidence(
                peak_intensity=0.74, mean_intensity=0.5, peak_second=1433, baseline=0.1
            )
        }
    )
    cfg = AggregationConfig(merge_gap_seconds=15, topic_split_similarity=None)
    m = MomentRanker(cfg).rank(f.video(), [f.result(T, [ts]), f.result(R, [rp])])[0]
    assert m.interval.start == 1275  # 1276 - 1 s padding
    assert m.interval.start <= 1433 <= m.interval.end
    assert m.interval.duration <= cfg.max_moment_seconds + 2 * cfg.edge_padding_seconds


def test_edge_padding_adds_one_second_each_side_and_respects_bounds() -> None:
    c = Consolidator(AggregationConfig(min_moment_seconds=1))
    iv = c.final_interval(c.group([f.candidate(T, 100, 140)])[0], 3600)
    assert (iv.start, iv.end) == (99, 141)
    iv = c.final_interval(c.group([f.candidate(T, 0, 40)])[0], 40.5)
    assert (iv.start, iv.end) == (0, 40.5)  # never before 0 nor after the video end
    c = Consolidator(AggregationConfig(min_moment_seconds=1, edge_padding_seconds=0))
    iv = c.final_interval(c.group([f.candidate(T, 100, 140)])[0], 3600)
    assert (iv.start, iv.end) == (100, 140)
