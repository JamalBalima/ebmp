"""Recommendation Engine: mood category -> valence/arousal target -> song, with a reason."""
import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))

# Target (valence, arousal) for each core category and refinement (0..1 scales).
TARGETS = {
    "joy": (0.80, 0.70), "sadness": (0.25, 0.25), "anger": (0.25, 0.80),
    "fear": (0.30, 0.55), "surprise": (0.70, 0.80), "neutral": (0.55, 0.45),
    "love": (0.75, 0.40),
}
REFINEMENTS = {
    "joy": ["content", "proud", "optimistic", "playful"],
    "sadness": ["lonely", "hurt", "disappointed", "bored"],
    "anger": ["frustrated", "annoyed", "jealous", "disgusted"],
    "fear": ["anxious", "insecure", "nervous", "scared"],
    "surprise": ["amazed", "confused", "excited", "startled"],
    "neutral": ["calm", "focused"],
    "love": ["peaceful", "affectionate", "longing"],
}
# Small nudges for refinements (calmer or more energetic than the core).
NUDGE = {"content": (0, -0.2), "playful": (0, 0.1), "lonely": (0, -0.1), "bored": (0.1, -0.15),
         "frustrated": (0, -0.1), "anxious": (0, 0.1), "calm": (0, -0.15), "focused": (0, -0.05),
         "peaceful": (0, -0.15), "excited": (0, 0.1)}
ORIGINAL = {"angry": "anger", "happy": "joy", "sad": "sadness", "neutral": "neutral"}


class Recommender:
    def __init__(self, path=os.path.join(HERE, "song_catalog.json")):
        with open(path, encoding="utf-8") as f:
            self.songs = json.load(f)["songs"]
        self.by_id = {s["id"]: s for s in self.songs}

    def target(self, category, refinement=None):
        v, a = TARGETS.get(category, TARGETS["neutral"])
        dv, da = NUDGE.get(refinement, (0, 0))
        return min(max(v + dv, 0), 1), min(max(a + da, 0), 1)

    def score(self, song, category, refinement, ratings):
        v, a = self.target(category, refinement)
        # Arousal is weighted more: it separates calm from energetic songs better than key mode does.
        s = -math.hypot(song["valence"] - v, 1.5 * (song["arousal"] - a))
        if ORIGINAL.get(song.get("original_mood")) == category:
            s += 0.10  # the original player's hand mapping is a weak prior
        s += 0.25 * ratings.get(str(song["id"]), {}).get(category, 0)  # listener's ratings
        return s

    def reason(self, song, category, refinement):
        tempo = song["tempo"]
        pace = "slow" if tempo < 90 else "moderate" if tempo < 115 else "upbeat"
        energy = "low" if song["energy"] < 0.35 else "medium" if song["energy"] < 0.7 else "high"
        r = "%s %s, %d BPM (%s), %s energy" % (song["key"], song["mode"], tempo, pace, energy)
        mood = refinement or category
        r += " — fits %s" % mood
        if song.get("uncertain"):
            r += " (key estimate uncertain)"
        return r

    def recommend(self, category, refinement=None, ratings=None, exclude=()):
        ratings = ratings or {}
        pool = [s for s in self.songs if s["id"] not in set(exclude)] or self.songs
        ranked = sorted(pool, key=lambda s: self.score(s, category, refinement, ratings), reverse=True)
        pick = random.choice(ranked[:2]) if len(ranked) > 1 else ranked[0]  # a little variety
        out = dict(pick)
        out["reason"] = self.reason(pick, category, refinement)
        out["url"] = "/media/songs/" + pick["file"]
        out["art_url"] = "/media/art/%s.jpg" % pick["art"] if pick.get("art") else None
        return out
