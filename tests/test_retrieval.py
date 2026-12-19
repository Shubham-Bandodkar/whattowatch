from app.retrieval import blended_score


def test_popular_well_rated_film_beats_obscure_one_at_equal_similarity():
    assert blended_score(0.70, 20000, 8.0) > blended_score(0.70, 60, 8.0)
    assert blended_score(0.70, 5000, 8.0) > blended_score(0.70, 5000, 5.0)


def test_boost_does_not_swamp_a_clearly_better_match():
    # A much closer match should still win against a blockbuster
    assert blended_score(0.80, 60, 6.0) > blended_score(0.68, 40000, 8.5)
