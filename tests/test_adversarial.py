"""Adversarial / edge-case tests for the recommender scoring logic.

Each test targets a specific failure mode the scorer is supposed to
handle gracefully: silent weight bugs, out-of-range numerics, unknown
labels, ghost artists, and contradictory profiles.
"""
import math

import pytest

from src.recommender import (
    DEFAULT_WEIGHTS,
    Recommender,
    RecommenderWarning,
    Song,
    UserProfile,
    _build_genre_profiles,
    recommend_songs,
    score_song,
)


def _catalog() -> list[Song]:
    """Small multi-genre catalog that covers the cases we probe.

    Deliberately includes: multi-song genres so profiles exist, a
    single-song genre (country) so cold-start fires, distinct artists
    for ghost-artist checks, and wide feature spread.
    """
    return [
        Song(1, "Sunrise City",   "Neon Echo",      "pop",       "happy",      0.82, 118, 0.84, 0.79, 0.18),
        Song(2, "Gym Hero",       "Max Pulse",      "pop",       "intense",    0.93, 132, 0.77, 0.88, 0.05),
        Song(3, "Midnight Coding","LoRoom",         "lofi",      "chill",      0.42,  78, 0.56, 0.62, 0.71),
        Song(4, "Focus Flow",     "LoRoom",         "lofi",      "focused",    0.40,  80, 0.59, 0.60, 0.78),
        Song(5, "Storm Runner",   "Voltline",       "rock",      "intense",    0.91, 152, 0.48, 0.66, 0.10),
        Song(6, "Thunder Strike", "Iron Verdict",   "metal",     "intense",    0.96, 160, 0.35, 0.58, 0.04),
        Song(7, "Library Rain",   "Paper Lanterns", "lofi",      "chill",      0.35,  72, 0.60, 0.58, 0.86),
        Song(8, "Desert Mirage",  "Sandglass",      "folk",      "melancholic",0.25,  68, 0.32, 0.38, 0.82),
        Song(9, "Autumn Leaves",  "Paper Lanterns", "folk",      "relaxed",    0.22,  65, 0.45, 0.35, 0.94),
        Song(10,"Freeway Blues",  "Sandglass",      "country",   "moody",      0.38,  85, 0.42, 0.48, 0.70),
    ]


@pytest.fixture
def recommender() -> Recommender:
    return Recommender(_catalog())


@pytest.fixture
def songs_dicts() -> list[dict]:
    return [
        {
            "id": s.id, "title": s.title, "artist": s.artist,
            "genre": s.genre, "mood": s.mood, "energy": s.energy,
            "tempo_bpm": s.tempo_bpm, "valence": s.valence,
            "danceability": s.danceability, "acousticness": s.acousticness,
        }
        for s in _catalog()
    ]


# ---------------------------------------------------------------------------
# 1. Semantic contradictions — should not crash, should return a ranked list
# ---------------------------------------------------------------------------

def test_angry_chill_profile_does_not_crash(recommender):
    """High energy + chill mood + low tempo: conflicting but valid inputs."""
    user = UserProfile(
        favorite_genre="metal", favorite_mood="chill",
        target_energy=0.95, likes_acoustic=True, target_tempo=60,
    )
    results = recommender.recommend(user, k=3)
    assert len(results) == 3


def test_sad_banger_profile_warns_unknown_mood(recommender):
    """'sad' is not in the MOOD_SIMILARITY table; user should be warned."""
    user = UserProfile(
        favorite_genre="pop", favorite_mood="sad",
        target_energy=0.9, likes_acoustic=False,
    )
    with pytest.warns(RecommenderWarning, match="favorite_mood='sad'"):
        recommender.recommend(user, k=3)


# ---------------------------------------------------------------------------
# 2. Unknown / typo labels
# ---------------------------------------------------------------------------

def test_case_mismatch_genre_warns(recommender):
    """'Lofi' is not the same as 'lofi' — match is case-sensitive."""
    user = UserProfile(
        favorite_genre="Lofi", favorite_mood="chill",
        target_energy=0.4, likes_acoustic=True,
    )
    with pytest.warns(RecommenderWarning, match="favorite_genre='Lofi'"):
        recommender.recommend(user, k=3)


def test_unknown_genre_warns(recommender):
    user = UserProfile(
        favorite_genre="polka", favorite_mood="chill",
        target_energy=0.5, likes_acoustic=False,
    )
    with pytest.warns(RecommenderWarning, match="favorite_genre='polka'"):
        recommender.recommend(user, k=1)


def test_single_song_genre_warns_cold_start(recommender):
    """'country' exists in the catalog but has only one song → no centroid."""
    user = UserProfile(
        favorite_genre="country", favorite_mood="moody",
        target_energy=0.4, likes_acoustic=True,
    )
    with pytest.warns(RecommenderWarning, match="country"):
        recommender.recommend(user, k=1)


# ---------------------------------------------------------------------------
# 3. Out-of-range numeric targets → warn + clamp
# ---------------------------------------------------------------------------

def test_energy_above_one_is_clamped(recommender):
    user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=1.5, likes_acoustic=False,
    )
    with pytest.warns(RecommenderWarning, match="target_energy=1.5"):
        results = recommender.recommend(user, k=1)
    assert len(results) == 1


def test_clamped_target_matches_boundary_behavior(recommender):
    """target_energy=1.5 should score songs identically to target_energy=1.0."""
    profiles = recommender._genre_profiles
    song = recommender.songs[0]

    clamped_user = UserProfile("pop", "happy", target_energy=1.5, likes_acoustic=False)
    boundary_user = UserProfile("pop", "happy", target_energy=1.0, likes_acoustic=False)

    with pytest.warns(RecommenderWarning):
        clamped_score, _ = score_song(song, clamped_user, profiles)
    boundary_score, _ = score_song(song, boundary_user, profiles)
    assert clamped_score == pytest.approx(boundary_score)


def test_negative_valence_is_clamped(recommender):
    user = UserProfile(
        favorite_genre="lofi", favorite_mood="chill",
        target_energy=0.4, likes_acoustic=True, target_valence=-0.3,
    )
    with pytest.warns(RecommenderWarning, match="target_valence=-0.3"):
        recommender.recommend(user, k=1)


def test_tempo_above_max_is_clamped(recommender):
    user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.7, likes_acoustic=False, target_tempo=500,
    )
    with pytest.warns(RecommenderWarning, match="target_tempo=500"):
        recommender.recommend(user, k=1)


# ---------------------------------------------------------------------------
# 4. Weight validation
# ---------------------------------------------------------------------------

def test_all_zero_weights_raise_value_error(recommender):
    user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.7, likes_acoustic=False,
        weights={k: 0.0 for k in DEFAULT_WEIGHTS},
    )
    with pytest.raises(ValueError, match="sum to a positive number"):
        recommender.recommend(user, k=1)


def test_unknown_weight_key_raises_value_error(recommender):
    user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.7, likes_acoustic=False,
        weights={"vibes": 1.0},
    )
    with pytest.raises(ValueError, match="unknown weight keys"):
        recommender.recommend(user, k=1)


def test_negative_weight_raises_value_error(recommender):
    user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.7, likes_acoustic=False,
        weights={"energy": -1.0, "genre": 1.0},
    )
    with pytest.raises(ValueError, match="non-negative"):
        recommender.recommend(user, k=1)


def test_single_feature_weights_are_accepted(recommender):
    """A weight dict with only one valid key should work (not crash)."""
    user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.8, likes_acoustic=False,
        weights={"energy": 1.0},
    )
    results = recommender.recommend(user, k=2)
    assert len(results) == 2
    top = results[0]
    assert abs(top.energy - 0.8) <= 0.15


# ---------------------------------------------------------------------------
# 5. Ghost-artist penalty
# ---------------------------------------------------------------------------

def test_ghost_artist_warns_and_drops_weight(recommender):
    """A user whose favorite_artist isn't in the catalog should get a
    warning, and the scoring should match a profile with no artist set.
    """
    ghost_user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.7, likes_acoustic=False,
        favorite_artist="Taylor Swift",
    )
    no_artist_user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.7, likes_acoustic=False,
    )

    with pytest.warns(RecommenderWarning, match="Taylor Swift"):
        ghost_results = recommender.recommend(ghost_user, k=3)
    no_artist_results = recommender.recommend(no_artist_user, k=3)

    assert [s.id for s in ghost_results] == [s.id for s in no_artist_results]


def test_real_artist_still_gets_artist_bonus(recommender):
    """A present artist must raise that song's score above the no-artist
    baseline; this verifies the artist weight is actually applied (not
    dropped as a ghost)."""
    profiles = recommender._genre_profiles
    max_pulse_song = next(s for s in recommender.songs if s.artist == "Max Pulse")

    with_artist = UserProfile(
        "pop", "intense", target_energy=0.9, likes_acoustic=False,
        favorite_artist="Max Pulse",
    )
    without_artist = UserProfile(
        "pop", "intense", target_energy=0.9, likes_acoustic=False,
    )

    score_with, _ = score_song(max_pulse_song, with_artist, profiles)
    score_without, _ = score_song(max_pulse_song, without_artist, profiles)
    assert score_with > score_without


def test_ghost_artist_warns_in_functional_api(songs_dicts):
    prefs = {
        "genre": "pop", "mood": "happy", "energy": 0.7,
        "likes_acoustic": False, "artist": "Ghost Band",
    }
    with pytest.warns(RecommenderWarning, match="Ghost Band"):
        recommend_songs(prefs, songs_dicts, k=1)


# ---------------------------------------------------------------------------
# 6. Acousticness explicit override takes precedence over likes_acoustic
# ---------------------------------------------------------------------------

def test_explicit_acousticness_override_beats_likes_acoustic(recommender):
    """likes_acoustic=True + target_acousticness=0.0 should score an
    acoustic song LOWER than the same profile with no explicit override
    (because the override says "I actually want electronic")."""
    profiles = recommender._genre_profiles
    acoustic_song = next(s for s in recommender.songs if s.acousticness > 0.8)

    with_override = UserProfile(
        "lofi", "chill", target_energy=0.4, likes_acoustic=True,
        target_acousticness=0.0,
    )
    without_override = UserProfile(
        "lofi", "chill", target_energy=0.4, likes_acoustic=True,
    )

    override_score, _ = score_song(acoustic_song, with_override, profiles)
    baseline_score, _ = score_song(acoustic_song, without_override, profiles)
    assert override_score < baseline_score


# ---------------------------------------------------------------------------
# 7. Direct score_song still works (contract preserved)
# ---------------------------------------------------------------------------

def test_score_song_returns_finite_score_and_reason_list():
    songs = _catalog()
    profiles = _build_genre_profiles(songs)
    user = UserProfile(
        favorite_genre="pop", favorite_mood="happy",
        target_energy=0.8, likes_acoustic=False,
    )
    final, reasons = score_song(songs[0], user, profiles)
    assert math.isfinite(final)
    assert 0.0 <= final <= 1.0
    assert isinstance(reasons, list)
