"""Command line runner for the Music Recommender Simulation."""

from .recommender import load_songs, recommend_songs


HIGH_ENERGY_POP = {
    "genre":          "pop",
    "mood":           "intense",
    "energy":         0.90,
    "valence":        0.80,
    "danceability":   0.85,
    "acousticness":   0.10,
    "tempo":          130,
    "likes_acoustic": False,
}

CHILL_LOFI_STUDY = {
    "genre":          "lofi",
    "mood":           "chill",
    "energy":         0.35,
    "valence":        0.55,
    "danceability":   0.50,
    "acousticness":   0.80,
    "tempo":          78,
    "likes_acoustic": True,
}

DEEP_INTENSE_ROCK = {
    "genre":          "rock",
    "mood":           "intense",
    "energy":         0.92,
    "valence":        0.40,
    "danceability":   0.55,
    "acousticness":   0.05,
    "tempo":          150,
    "likes_acoustic": False,
}

MAYA_TASTE_PROFILE = {
    "genre":          "synthwave",
    "mood":           "moody",
    "artist":         "Neon Echo",
    "energy":         0.65,
    "valence":        0.55,
    "danceability":   0.70,
    "acousticness":   0.25,
    "tempo":          115,
    "likes_acoustic": False,
}

PROFILES = {
    "High-Energy Pop":      HIGH_ENERGY_POP,
    "Chill Lofi Study":     CHILL_LOFI_STUDY,
    "Deep Intense Rock":    DEEP_INTENSE_ROCK,
    "Late-Night Synthwave": MAYA_TASTE_PROFILE,
}


WIDTH = 72


def _format_prefs(user_prefs: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in user_prefs.items())


def print_recommendations(label: str, user_prefs: dict, recommendations, k: int) -> None:
    print()
    print("=" * WIDTH)
    print(f"  {label} — top {k}")
    print(f"  Profile: {_format_prefs(user_prefs)}")
    print("=" * WIDTH)

    for rank, (song, score, explanation) in enumerate(recommendations, 1):
        _, *reason_lines = explanation.split("\n")
        title = f"  #{rank}  {song['title']} — {song['artist']}"
        score_tag = f"[{score:.2f}]"
        pad = max(WIDTH - len(title) - len(score_tag), 2)

        print()
        print(title + " " * pad + score_tag)
        print(f"      {song['genre']} / {song['mood']}")
        for line in reason_lines:
            print(f"      {line.strip()}")


def main() -> None:
    songs = load_songs("data/songs.csv")
    k = 3
    for label, prefs in PROFILES.items():
        recommendations = recommend_songs(prefs, songs, k=k)
        print_recommendations(label, prefs, recommendations, k=k)
    print()


if __name__ == "__main__":
    main()
