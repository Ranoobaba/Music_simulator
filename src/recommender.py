import csv
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple


class RecommenderWarning(UserWarning):
    """Warning category for user-profile sanitization events (clamping,
    unknown labels, ghost artists). Tests can target this category via
    `pytest.warns(RecommenderWarning)`.
    """


@dataclass
class Song:
    """A single song record with categorical tags and audio features.

    Attributes:
        id (int): Unique identifier from the CSV.
        title (str): Display name, not used for scoring.
        artist (str): Performer name — used for exact-match artist scoring.
        genre (str): Categorical genre label (e.g. "synthwave", "lofi").
        mood (str): Categorical mood label (e.g. "moody", "chill").
        energy (float): 0.0–1.0. How loud/active the track feels.
        tempo_bpm (float): Beats per minute, typically 55–170.
        valence (float): 0.0–1.0. How positive/happy the track sounds.
        danceability (float): 0.0–1.0. How groove-oriented.
        acousticness (float): 0.0–1.0. 1.0 = fully acoustic, 0.0 = fully electronic.
    """
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float


@dataclass
class UserProfile:
    """A user's taste targets. Required fields mirror the starter test contract;
    optional fields unlock richer scoring.

    Required:
        favorite_genre (str): The user's preferred genre label.
        favorite_mood (str): The user's preferred mood label.
        target_energy (float): Desired energy value in [0, 1].
        likes_acoustic (bool): True → prefers acoustic songs (drives acousticness target).

    Optional:
        target_valence (float | None): Desired valence in [0, 1]. Defaults to 0.6 if unset.
        target_danceability (float | None): Desired danceability in [0, 1]. Defaults to 0.6.
        target_acousticness (float | None): Overrides likes_acoustic if provided.
        target_tempo (float | None): Desired BPM. Defaults to 110 if unset.
        favorite_artist (str | None): If set, enables artist-match sub-score.
        weights (dict[str, float] | None): Per-feature weights overriding DEFAULT_WEIGHTS.
    """
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    likes_acoustic: bool
    target_valence: Optional[float] = None
    target_danceability: Optional[float] = None
    target_acousticness: Optional[float] = None
    target_tempo: Optional[float] = None
    favorite_artist: Optional[str] = None
    weights: Optional[Dict[str, float]] = None


TEMPO_MAX = 200.0

SIGMAS = {
    "energy":       0.25,
    "valence":      0.30,
    "danceability": 0.30,
    "acousticness": 0.30,
    "tempo":        0.15,
}

DEFAULT_WEIGHTS = {
    "energy":       0.20,
    "valence":      0.10,
    "danceability": 0.10,
    "acousticness": 0.10,
    "tempo":        0.10,
    "genre":        0.15,
    "mood":         0.15,
    "artist":       0.10,
}

_MOOD_SIM_PAIRS = {
    ("chill", "relaxed"):       0.85,
    ("chill", "focused"):       0.70,
    ("relaxed", "focused"):     0.60,
    ("chill", "moody"):         0.40,
    ("relaxed", "moody"):       0.40,
    ("moody", "melancholic"):   0.80,
    ("happy", "energetic"):     0.75,
    ("intense", "energetic"):   0.80,
    ("happy", "relaxed"):       0.40,
    ("happy", "chill"):         0.35,
    ("melancholic", "relaxed"): 0.55,
    ("melancholic", "chill"):   0.45,
    ("focused", "moody"):       0.35,
}
MOOD_SIMILARITY = {tuple(sorted(k)): v for k, v in _MOOD_SIM_PAIRS.items()}

KNOWN_MOODS = frozenset(m for pair in _MOOD_SIM_PAIRS for m in pair)

_NUMERIC_RANGES: Dict[str, Tuple[float, float]] = {
    "energy":       (0.0, 1.0),
    "valence":      (0.0, 1.0),
    "danceability": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "tempo":        (0.0, TEMPO_MAX),
}

_MAX_EUCLIDEAN = math.sqrt(5)


def _clamp(name: str, value: float) -> float:
    """Clamp a user target into its allowed range, warning if out of bounds.

    Args:
        name (str): One of _NUMERIC_RANGES keys (energy/valence/...).
        value (float): The user-supplied target.

    Returns:
        float: value if in range, else the nearer bound. Emits a
        RecommenderWarning when clamping occurs.
    """
    lo, hi = _NUMERIC_RANGES[name]
    if value < lo or value > hi:
        warnings.warn(
            f"target_{name}={value!r} outside [{lo}, {hi}]; clamping",
            RecommenderWarning,
            stacklevel=2,
        )
        return max(lo, min(hi, value))
    return value


def _validate_weights(weights: Optional[Dict[str, float]]) -> None:
    """Reject obviously broken weight dicts early with a clear ValueError.

    Args:
        weights (dict | None): User-supplied weight overrides.

    Raises:
        ValueError: if weights contain unknown keys, any negative value, or
            sum to zero (which would cause a ZeroDivisionError downstream).
    """
    if weights is None:
        return
    unknown = set(weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"unknown weight keys: {sorted(unknown)}")
    if any(w < 0 for w in weights.values()):
        raise ValueError(f"weight values must be non-negative, got {dict(weights)}")
    if sum(weights.values()) <= 0:
        raise ValueError(
            f"weight values must sum to a positive number, got {sum(weights.values())}"
        )


def _gaussian(x: float, target: float, sigma: float) -> float:
    """Gaussian closeness score — 1.0 when x == target, decays smoothly to 0.

    Args:
        x (float): Observed value (e.g. song.energy).
        target (float): Desired value (e.g. user.target_energy).
        sigma (float): Tolerance. Smaller sigma → sharper penalty for misses.

    Returns:
        float: A value in (0, 1], specifically exp(-((x - target) / sigma)**2).
    """
    return math.exp(-((x - target) / sigma) ** 2)


def _mood_score(song_mood: str, user_mood: str) -> float:
    """Hand-coded similarity score for mood pairs.

    Args:
        song_mood (str): Mood label from the song.
        user_mood (str): Mood label from the user profile.

    Returns:
        float: 1.0 if moods are identical, else a value in [0, 1] looked up
        from MOOD_SIMILARITY (order-independent). Returns 0.0 for unknown pairs.
    """
    if song_mood == user_mood:
        return 1.0
    return MOOD_SIMILARITY.get(tuple(sorted([song_mood, user_mood])), 0.0)


def _build_genre_profiles(songs: List[Song]) -> Dict[str, Tuple[float, ...]]:
    """Compute a 5-dimensional averaged feature profile for each genre.

    Used for feature-based genre similarity: each genre is represented as a
    point in audio-feature space, and similarity between two genres is the
    distance between their centroids.

    Args:
        songs (List[Song]): All songs in the catalog.

    Returns:
        Dict[str, Tuple[float, float, float, float, float]]: Mapping from
        genre name to a 5-tuple of (energy, tempo/TEMPO_MAX, valence,
        danceability, acousticness). Genres with fewer than 2 songs are
        omitted to avoid meaningless single-point profiles (cold-start guard).
    """
    buckets: Dict[str, List[Tuple[float, ...]]] = defaultdict(list)
    for s in songs:
        buckets[s.genre].append(
            (s.energy, s.tempo_bpm / TEMPO_MAX, s.valence, s.danceability, s.acousticness)
        )
    profiles: Dict[str, Tuple[float, ...]] = {}
    for genre, rows in buckets.items():
        if len(rows) < 2:
            continue
        profiles[genre] = tuple(sum(col) / len(col) for col in zip(*rows))
    return profiles


def _genre_score(song_genre: str, user_genre: str,
                 profiles: Dict[str, Tuple[float, ...]]) -> float:
    """Similarity score between two genres, with cold-start fallback.

    Args:
        song_genre (str): Genre label from the song.
        user_genre (str): Genre label from the user profile.
        profiles (Dict[str, Tuple[float, ...]]): Output of _build_genre_profiles.

    Returns:
        float: 1.0 for exact match. Otherwise 1 - (euclidean_distance /
        sqrt(5)), clamped to [0, 1]. Returns 0.0 if either genre has no
        profile (cold start — too few songs to average).
    """
    if song_genre == user_genre:
        return 1.0
    if song_genre not in profiles or user_genre not in profiles:
        return 0.0
    a, b = profiles[song_genre], profiles[user_genre]
    dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return max(0.0, 1.0 - dist / _MAX_EUCLIDEAN)


def _resolve_acousticness_target(user: UserProfile) -> float:
    """Pick an acousticness target, preferring explicit value over likes_acoustic bool.

    Args:
        user (UserProfile): The user profile.

    Returns:
        float: user.target_acousticness if set, else 0.8 (likes_acoustic=True)
        or 0.2 (likes_acoustic=False).
    """
    if user.target_acousticness is not None:
        return user.target_acousticness
    return 0.8 if user.likes_acoustic else 0.2


def _target_or(user_value: Optional[float], fallback: float) -> float:
    """Return user_value if it is not None, otherwise return fallback.

    Args:
        user_value (float | None): Possibly unset user target.
        fallback (float): Default to use when user_value is None.

    Returns:
        float: The resolved target value.
    """
    return fallback if user_value is None else user_value


def score_song(song: Song, user: UserProfile,
               genre_profiles: Dict[str, Tuple[float, ...]]
               ) -> Tuple[float, List[str]]:
    """Score a single song against a user's taste profile.

    Combines eight sub-scores — five Gaussian closeness scores on numerical
    features (energy, valence, danceability, acousticness, tempo) and three
    categorical scores (genre profile-based, mood table-based, artist exact
    match) — into a single weighted average in [0, 1]. Also emits a
    human-readable list of reasons sorted by each feature's contribution.

    Args:
        song (Song): The song being scored.
        user (UserProfile): The user's taste targets and optional weights.
        genre_profiles (Dict[str, Tuple[float, ...]]): Pre-computed genre
            centroids from _build_genre_profiles(all_songs).

    Returns:
        Tuple[float, List[str]]:
            - final_score (float): Weighted average of all sub-scores, in [0, 1].
            - reasons (List[str]): Pre-formatted lines like "+0.15  mood match (moody)",
              sorted by contribution descending. Sub-scores contributing less
              than 0.02 are filtered out to keep the list readable.
    """
    _validate_weights(user.weights)
    if user.favorite_mood and user.favorite_mood not in KNOWN_MOODS:
        warnings.warn(
            f"favorite_mood={user.favorite_mood!r} is not in the mood-similarity "
            f"table; mood score will be 0 for all non-exact matches",
            RecommenderWarning,
            stacklevel=2,
        )
    if user.favorite_genre and user.favorite_genre not in genre_profiles:
        warnings.warn(
            f"favorite_genre={user.favorite_genre!r} has no centroid in the "
            f"catalog (unknown label or fewer than 2 songs); genre score will "
            f"be 0 for all non-exact matches",
            RecommenderWarning,
            stacklevel=2,
        )

    resolved_targets = {
        "energy":       _clamp("energy", user.target_energy),
        "valence":      _clamp("valence", _target_or(user.target_valence, 0.6)),
        "danceability": _clamp("danceability", _target_or(user.target_danceability, 0.6)),
        "acousticness": _clamp("acousticness", _resolve_acousticness_target(user)),
        "tempo":        _clamp("tempo", _target_or(user.target_tempo, 110)),
    }

    sub = {
        "energy":       _gaussian(song.energy, resolved_targets["energy"], SIGMAS["energy"]),
        "valence":      _gaussian(song.valence, resolved_targets["valence"], SIGMAS["valence"]),
        "danceability": _gaussian(song.danceability, resolved_targets["danceability"], SIGMAS["danceability"]),
        "acousticness": _gaussian(song.acousticness, resolved_targets["acousticness"], SIGMAS["acousticness"]),
        "tempo":        _gaussian(song.tempo_bpm / TEMPO_MAX,
                                  resolved_targets["tempo"] / TEMPO_MAX,
                                  SIGMAS["tempo"]),
        "genre":        _genre_score(song.genre, user.favorite_genre, genre_profiles),
        "mood":         _mood_score(song.mood, user.favorite_mood),
        "artist":       1.0 if user.favorite_artist and song.artist == user.favorite_artist else 0.0,
    }
    weights = dict(user.weights) if user.weights else dict(DEFAULT_WEIGHTS)
    if not user.favorite_artist:
        weights.pop("artist", None)
    total_w = sum(weights.values())
    final = sum(weights[k] * sub[k] for k in weights) / total_w

    reasons = _build_reasons(sub, weights, total_w, song, user, resolved_targets)
    return final, reasons


def _build_reasons(sub: Dict[str, float], weights: Dict[str, float],
                   total_w: float, song: Song, user: UserProfile,
                   resolved_targets: Dict[str, float]) -> List[str]:
    """Format per-feature sub-scores into a contribution-sorted reason list.

    Args:
        sub (Dict[str, float]): Feature-name → raw sub-score in [0, 1].
        weights (Dict[str, float]): Feature-name → weight (may omit "artist").
        total_w (float): Sum of weights (used to normalize contributions).
        song (Song): Source song, used by _reason_detail for human phrasing.
        user (UserProfile): User profile, used by _reason_detail for targets.

    Returns:
        List[str]: Lines like "+0.17  energy 0.75 vs target 0.65", sorted by
        contribution (weight * score / total_w) descending. Contributions
        below 0.02 are filtered.
    """
    scored: List[Tuple[float, str]] = []
    for key, score in sub.items():
        if key not in weights:
            continue
        contribution = weights[key] * score / total_w
        if contribution < 0.02:
            continue
        scored.append((contribution, _reason_detail(key, score, song, user, resolved_targets)))
    scored.sort(reverse=True)
    return [f"+{c:.2f}  {d}" for c, d in scored]


def _reason_detail(key: str, score: float, song: Song, user: UserProfile,
                   resolved_targets: Dict[str, float]) -> str:
    """Produce the human-readable explanation string for a single sub-score.

    Args:
        key (str): Feature name. One of: "genre", "mood", "artist", "energy",
            "valence", "danceability", "acousticness", "tempo".
        score (float): The raw sub-score in [0, 1] for this feature.
        song (Song): Source song.
        user (UserProfile): User profile.

    Returns:
        str: Phrasing adapted to the feature — e.g. "genre match (synthwave)"
        for an exact match, or "genre similar (pop ~ synthwave, 0.89)" for a
        profile-based match. Falls back to the raw key name for unknown features.
    """
    if key == "genre":
        if song.genre == user.favorite_genre:
            return f"genre match ({song.genre})"
        return f"genre similar ({song.genre} ~ {user.favorite_genre}, {score:.2f})"
    if key == "mood":
        if song.mood == user.favorite_mood:
            return f"mood match ({song.mood})"
        return f"mood similar ({song.mood} ~ {user.favorite_mood}, {score:.2f})"
    if key == "artist":
        return f"artist match ({song.artist})"
    if key == "energy":
        return f"energy {song.energy:.2f} vs target {resolved_targets['energy']:.2f}"
    if key == "valence":
        return f"valence {song.valence:.2f} vs target {resolved_targets['valence']:.2f}"
    if key == "danceability":
        return f"danceability {song.danceability:.2f} vs target {resolved_targets['danceability']:.2f}"
    if key == "acousticness":
        return f"acousticness {song.acousticness:.2f} vs target {resolved_targets['acousticness']:.2f}"
    if key == "tempo":
        return f"tempo {song.tempo_bpm:.0f} bpm vs target {resolved_targets['tempo']:.0f}"
    return key


def _explain(reasons: List[str], song: Song) -> str:
    """Combine a header and indented reason lines into one displayable string.

    Args:
        reasons (List[str]): Pre-formatted reason lines (from _build_reasons).
        song (Song): Source song for the header line.

    Returns:
        str: Multi-line string. First line: "Title by Artist (genre/mood)".
        Subsequent lines: "  +0.XX  reason" (2-space indented). If the
        reasons list is empty, returns just the header.
    """
    header = f"{song.title} by {song.artist} ({song.genre}/{song.mood})"
    if not reasons:
        return header
    return header + "\n  " + "\n  ".join(reasons)


def _drop_ghost_artist(user: UserProfile, artists: set) -> UserProfile:
    """If the user's favorite_artist is not in the catalog, clear it (and warn).

    Without this cleanup, the default weights keep `artist` in the mix even
    when no song can possibly match, silently shaving ~10% off every score.

    Args:
        user (UserProfile): Incoming user profile.
        artists (set[str]): All artist names present in the catalog.

    Returns:
        UserProfile: The same profile, or a copy with favorite_artist=None
        if the artist was a ghost.
    """
    if user.favorite_artist and user.favorite_artist not in artists:
        warnings.warn(
            f"favorite_artist={user.favorite_artist!r} not in catalog; "
            f"artist weight will be dropped from scoring",
            RecommenderWarning,
            stacklevel=3,
        )
        return replace(user, favorite_artist=None)
    return user


class Recommender:
    """Object-oriented recommender. Caches the genre profiles on init so
    per-query scoring is O(n_songs) without re-averaging.
    """

    def __init__(self, songs: List[Song]):
        """Build the catalog and pre-compute genre profiles.

        Args:
            songs (List[Song]): All songs available for recommendation.
        """
        self.songs = songs
        self._genre_profiles = _build_genre_profiles(songs)
        self._artists = {s.artist for s in songs}

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        """Return the top-k songs for a user, sorted by score descending.

        Args:
            user (UserProfile): The target user.
            k (int): How many recommendations to return. Defaults to 5.

        Returns:
            List[Song]: Up to k songs, highest-scored first. Returns fewer
            than k only if the catalog is smaller than k.
        """
        user = _drop_ghost_artist(user, self._artists)
        scored = [
            (song, score_song(song, user, self._genre_profiles)[0])
            for song in self.songs
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [song for song, _ in scored[:k]]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        """Produce a multi-line explanation of why a song scores as it does.

        Args:
            user (UserProfile): The user being compared against.
            song (Song): The song to explain.

        Returns:
            str: Human-readable multi-line explanation (header + indented
            reasons). Never empty.
        """
        user = _drop_ghost_artist(user, self._artists)
        _, reasons = score_song(song, user, self._genre_profiles)
        return _explain(reasons, song)


def load_songs(csv_path: str) -> List[Dict]:
    """Read songs.csv into a list of dicts, casting numeric columns to their types.

    Uses csv.DictReader so each row becomes a dict keyed by the CSV header.
    IMPORTANT: DictReader returns every value as a string; this function
    casts id to int and the five audio features to float so downstream math
    works. String fields (title, artist, genre, mood) are left as-is.

    Args:
        csv_path (str): Path to a CSV with the header:
            id,title,artist,genre,mood,energy,tempo_bpm,valence,danceability,acousticness

    Returns:
        List[Dict[str, int | str | float]]: One dict per row, with correctly
        typed values.
    """
    songs: List[Dict] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            songs.append({
                "id": int(row["id"]),
                "title": row["title"],
                "artist": row["artist"],
                "genre": row["genre"],
                "mood": row["mood"],
                "energy": float(row["energy"]),
                "tempo_bpm": float(row["tempo_bpm"]),
                "valence": float(row["valence"]),
                "danceability": float(row["danceability"]),
                "acousticness": float(row["acousticness"]),
            })
    return songs


_SONG_FIELDS = (
    "id", "title", "artist", "genre", "mood",
    "energy", "tempo_bpm", "valence", "danceability", "acousticness",
)


def _dict_to_song(d: Dict) -> Song:
    """Construct a Song dataclass from a dict produced by load_songs.

    Args:
        d (Dict): A dict with keys matching _SONG_FIELDS and values of the
            correct types (int for id, float for numerics, str for labels).

    Returns:
        Song: A typed Song instance.
    """
    return Song(**{k: d[k] for k in _SONG_FIELDS})


def recommend_songs(user_prefs: Dict, songs: List[Dict],
                    k: int = 5) -> List[Tuple[Dict, float, str]]:
    """Functional recommender entry point — operates on dicts end-to-end.

    Converts the dict-shaped user preferences into a UserProfile, scores every
    song, sorts by score, and returns the top-k as triples of
    (original_song_dict, final_score, explanation_string).

    Args:
        user_prefs (Dict): Dict with keys "genre", "mood", "energy" (required
            for parity with the starter test), plus optional "valence",
            "danceability", "acousticness", "tempo", "artist", "likes_acoustic".
        songs (List[Dict]): Output of load_songs.
        k (int): Number of recommendations to return. Defaults to 5.

    Returns:
        List[Tuple[Dict, float, str]]: Up to k items, each a triple of
            (song_dict, score_in_[0,1], multi_line_explanation).
    """
    song_objs = [_dict_to_song(d) for d in songs]
    profiles = _build_genre_profiles(song_objs)
    artists = {s.artist for s in song_objs}

    user = UserProfile(
        favorite_genre=user_prefs.get("genre", ""),
        favorite_mood=user_prefs.get("mood", ""),
        target_energy=float(user_prefs.get("energy", 0.5)),
        likes_acoustic=bool(user_prefs.get("likes_acoustic", False)),
        target_valence=user_prefs.get("valence"),
        target_danceability=user_prefs.get("danceability"),
        target_acousticness=user_prefs.get("acousticness"),
        target_tempo=user_prefs.get("tempo"),
        favorite_artist=user_prefs.get("artist"),
    )
    user = _drop_ghost_artist(user, artists)

    scored: List[Tuple[Dict, float, str]] = []
    for song_dict, song_obj in zip(songs, song_objs):
        final, reasons = score_song(song_obj, user, profiles)
        scored.append((song_dict, final, _explain(reasons, song_obj)))
    scored.sort(key=lambda triple: triple[1], reverse=True)
    return scored[:k]
