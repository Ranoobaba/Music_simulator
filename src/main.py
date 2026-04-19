"""Command line runner for the Music Recommender Simulation."""

from .recommender import load_songs, recommend_songs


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


WIDTH = 72


def _format_prefs(user_prefs: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in user_prefs.items())


def print_recommendations(user_prefs: dict, recommendations, k: int) -> None:
    print()
    print("=" * WIDTH)
    print(f"  Top {k} recommendations")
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

    print()
    print("=" * WIDTH)
    print()


def main() -> None:
    songs = load_songs("data/songs.csv")
    k = 5

    recommendations = recommend_songs(MAYA_TASTE_PROFILE, songs, k=k)
    print_recommendations(MAYA_TASTE_PROFILE, recommendations, k=k)


if __name__ == "__main__":
    main()
