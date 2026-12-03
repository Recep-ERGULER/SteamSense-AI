# ==========================================================================
# topic_model.py — Konu ataması
# --------------------------------------------------------------------------
# Her yoruma 7 konudan birini (performans, hata, grafik, dünya, oynanış,
# içerik, arayüz) önce anahtar kelimeyle, gerekirse anlamsal benzerlikle
# (Sentence Transformers) atar; emin olunamazsa 'General / Other'.
# ==========================================================================

from functools import lru_cache
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MIN_SEMANTIC_SCORE = 0.45
MIN_MARGIN = 0.06


TOPIC_CONFIG = {

    "Performance": {
        "description": (
            "technical game performance including FPS, frame rate, "
            "lag, stuttering, freezes, optimization and loading speed"
        ),
        "keywords": [
            "fps",
            "frame rate",
            "framerate",
            "lag",
            "laggy",
            "stutter",
            "stuttering",
            "optimization",
            "optimisation",
            "performance",
            "freeze",
            "freezing",
            "low fps",
            "frame drop",
            "frame drops",
        ],
    },

    "Bugs & Technical Issues": {
        "description": (
            "bugs, crashes, glitches, broken features, errors, "
            "technical problems and save issues"
        ),
        "keywords": [
            "bug",
            "bugs",
            "buggy",
            "glitch",
            "glitches",
            "crash",
            "crashes",
            "crashing",
            "broken",
            "error",
            "errors",
            "save corrupted",
            "corrupted save",
            "game breaking",
        ],
    },

    "Graphics & Visuals": {
        "description": (
            "graphics, visual quality, lighting, textures, water, "
            "clouds, graphical effects and scenery"
        ),
        "keywords": [
            "graphics",
            "graphic",
            "visual",
            "visuals",
            "texture",
            "textures",
            "lighting",
            "water",
            "cloud",
            "clouds",
            "scenery",
            "looks amazing",
            "looks gorgeous",
        ],
    },

    "World Generation": {
        "description": (
            "procedural planet generation, terrain generation, "
            "biomes, flora, fauna and changes to planets"
        ),
        "keywords": [
            "world generation",
            "planet generation",
            "procedural generation",
            "terrain",
            "biome",
            "biomes",
            "flora",
            "fauna",
            "planet changed",
            "planets changed",
            "terrain generation",
        ],
    },

    "Gameplay": {
        "description": (
            "gameplay mechanics including exploration, combat, "
            "building, crafting, missions, movement and controls"
        ),
        "keywords": [
            "gameplay",
            "combat",
            "exploration",
            "explore",
            "building",
            "crafting",
            "mission",
            "missions",
            "movement",
            "mechanics",
            "gameplay loop",
        ],
    },

    "Content & Update Features": {
        "description": (
            "new update content, new features, expeditions, ships, "
            "creatures, items, rewards and additions"
        ),
        "keywords": [
            "new content",
            "new feature",
            "new features",
            "update",
            "expedition",
            "expeditions",
            "new ship",
            "new ships",
            "new creature",
            "new creatures",
            "new items",
            "new update",
        ],
    },

    "UI & Quality of Life": {
        "description": (
            "user interface, menus, inventory, navigation, "
            "accessibility and quality of life features"
        ),
        "keywords": [
            "ui",
            "user interface",
            "menu",
            "menus",
            "inventory",
            "quality of life",
            "qol",
            "interface",
            "accessibility",
            "navigation",
            "hud",
        ],
    },
}


# Oyuna özgü ek anahtar kelimeler. Konu etiketleri bütün oyunlarda aynı
# kalır (chatbot ve arayüz aynı kategorileri kullanır); yalnızca o oyunun
# terimleri ilgili kategoriye eklenir. NMS için ek yoktur, yani mevcut
# NMS etiketlemesi değişmez.
GAME_TOPIC_KEYWORDS = {
    "cs2": {
        "Performance": ["subtick", "tick rate", "tickrate", "128 tick", "64 tick",
                        "input lag", "ping", "packet loss"],
        "Bugs & Technical Issues": ["hit registration", "hitreg", "desync",
                                    "server issues", "servers", "vac", "anti cheat",
                                    "anticheat", "cheater", "cheaters", "cheating",
                                    "hacker", "hackers", "hackers everywhere", "spinbot"],
        "Gameplay": ["matchmaking", "premier", "ranked", "competitive", "elo",
                     "weapon", "weapons", "maps", "map pool", "smurf", "smurfs",
                     "teammates", "toxic"],
        "Content & Update Features": ["armory", "charm", "charms", "case", "cases",
                                      "skin", "skins", "operation", "pass", "battle pass",
                                      "collection", "stickers"],
    },
    "helldivers2": {
        "Bugs & Technical Issues": ["server", "servers", "disconnect", "disconnected",
                                    "psn", "playstation network", "account linking",
                                    "anti cheat", "nprotect", "gameguard"],
        "Gameplay": ["difficulty", "difficulty 10", "super helldive", "nerf", "nerfs",
                     "nerfed", "buff", "buffs", "stratagem", "stratagems", "weapons",
                     "balance", "balancing", "automatons", "terminids",
                     "squad", "co-op", "coop"],
        "Content & Update Features": ["warbond", "warbonds", "escalation of freedom",
                                      "new enemies", "new missions", "new planets",
                                      "new biome", "new biomes"],
        "World Generation": ["planet", "planets", "biome", "biomes", "map generation"],
    },
    "cyberpunk2077": {
        "Gameplay": ["driving", "car combat", "vehicle combat", "cyberware", "netrunner",
                     "netrunning", "build", "builds", "stealth", "side quests", "gigs"],
        "Content & Update Features": ["2.2", "update 2.2", "phantom liberty", "dlc",
                                      "photo mode", "car customization", "new cars",
                                      "johnny", "expansion"],
        "World Generation": ["night city", "open world", "city", "districts"],
    },
    "bg3": {
        "Gameplay": ["turn based", "turn-based", "dice", "party", "companions", "class",
                     "classes", "subclass", "subclasses", "spells", "dialogue", "choices",
                     "romance", "story", "honour mode", "honor mode", "dnd", "d&d"],
        "Content & Update Features": ["patch 7", "evil endings", "new endings", "mod",
                                      "mods", "modding", "mod manager", "mod support",
                                      "split screen", "splitscreen"],
        "Bugs & Technical Issues": ["save file", "corrupted", "act 3"],
    },
    "eldenring": {
        "Gameplay": ["boss", "bosses", "difficulty", "difficult", "dodge", "build",
                     "builds", "souls", "soulslike", "scadutree", "blessing", "spirit ash",
                     "parry", "messmer", "rellana", "radahn"],
        "Content & Update Features": ["dlc", "erdtree", "shadow of the erdtree", "expansion",
                                      "new weapons", "new bosses", "price"],
        "World Generation": ["map", "open world", "land of shadow", "world design",
                             "level design", "legacy dungeon"],
    },
    "dota2": {
        "Gameplay": ["hero", "heroes", "meta", "facets", "innate", "balance", "nerf",
                     "buff", "matchmaking", "mmr", "ranked", "teammates", "toxic",
                     "smurf", "smurfs", "laning", "items"],
        "Content & Update Features": ["crownfall", "7.36", "act ii", "act 2", "battle pass",
                                      "arcana", "cosmetics", "event", "minigame"],
        "Bugs & Technical Issues": ["server", "servers", "abandon", "cheater", "cheaters"],
    },
    "rust": {
        "Gameplay": ["pvp", "pve", "raid", "raids", "raiding", "base", "bases", "farm",
                     "farming", "grind", "wipe", "wipes", "zerg", "clans", "offline raid",
                     "naked", "loot"],
        "Content & Update Features": ["world update", "world update 2.0", "new monument",
                                      "monuments", "skins", "dlc"],
        "World Generation": ["procedural map", "map", "terrain", "biome", "biomes", "rivers",
                             "monument placement"],
        "Bugs & Technical Issues": ["cheater", "cheaters", "hacker", "hackers", "eac",
                                    "server", "servers", "desync"],
    },
    "apex": {
        "Gameplay": ["legend", "legends", "ranked", "matchmaking", "sbmm", "aim assist",
                     "meta", "weapons", "balance", "teammates", "solo queue", "movement"],
        "Content & Update Features": ["shockwave", "season 22", "battle pass", "battlepass",
                                      "event", "skins", "heirloom", "e-district",
                                      "new map", "season"],
        "Bugs & Technical Issues": ["server", "servers", "cheater", "cheaters", "hacker",
                                    "hackers", "anti cheat", "anticheat", "linux",
                                    "steam deck", "code:net", "disconnect"],
    },
    "pubg": {
        "Gameplay": ["ranked", "matchmaking", "bots", "bot", "weapons", "vehicles",
                     "squads", "solo", "duo", "recoil", "zone", "blue zone"],
        "Content & Update Features": ["32.1", "update 32.1", "region merge", "skins",
                                      "crates", "survivor pass", "battle pass", "event",
                                      "new map", "maps", "rondo", "erangel", "miramar"],
        "Bugs & Technical Issues": ["server", "servers", "cheater", "cheaters", "hacker",
                                    "hackers", "anti cheat", "anticheat", "desync", "ping",
                                    "region"],
    },
}


def topic_config_for(game=None):
    """Seçilen oyun için konu ayarları (ek anahtar kelimelerle birlikte)."""
    extras = GAME_TOPIC_KEYWORDS.get(game or "", {})
    config = {}
    for name, item in TOPIC_CONFIG.items():
        keywords = list(item["keywords"])
        keywords += [k for k in extras.get(name, []) if k not in keywords]
        config[name] = {"description": item["description"], "keywords": keywords}
    return config


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(
        DEFAULT_EMBEDDING_MODEL
    )


def keyword_score(text, keywords):
    text = text.lower()

    count = 0

    for keyword in keywords:
        keyword = keyword.lower()

        pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"

        if re.search(pattern, text):
            count += 1

    return count


def assign_topics(
    df: pd.DataFrame,
    text_column: str = "review",
    batch_size: int = 64,
    game: str | None = None,
) -> pd.DataFrame:
    """Her yoruma bir konu, güven puanı ve atama yöntemi ekler.

    Önce anahtar kelimeler sayılır; eşitlik varsa veya hiç kelime yoksa
    yorumun anlamsal benzerliği (MiniLM) konu tanımlarıyla karşılaştırılır.
    """
    out = df.copy()
    topic_config = topic_config_for(game)

    texts = (
        out[text_column]
        .fillna("")
        .astype(str)
        .tolist()
    )

    topic_names = list(topic_config.keys())

    topic_descriptions = [
        topic_config[name]["description"]
        for name in topic_names
    ]

    # Konu tanımlarını ve yorumları aynı vektör uzayına çevir; kosinüs
    # benzerliği normalleştirilmiş vektörlerin iç çarpımıdır.
    model = get_embedding_model()

    print(
        f"{len(texts)} yorum için konu analizi yapılıyor..."
    )

    topic_embeddings = model.encode(
        topic_descriptions,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    review_embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=True,
    )

    semantic_scores = np.matmul(
        review_embeddings,
        topic_embeddings.T
    )

    final_topics = []
    final_scores = []
    detection_methods = []

    for row_index, text in enumerate(texts):

        # ---------------------------------------
        # 1. KEYWORD KONTROLÜ
        # ---------------------------------------

        keyword_scores = {
            topic: keyword_score(
                text,
                topic_config[topic]["keywords"]
            )
            for topic in topic_names
        }

        max_keyword_score = max(
            keyword_scores.values()
        )

        if max_keyword_score > 0:

            candidates = [
                topic
                for topic, score
                in keyword_scores.items()
                if score == max_keyword_score
            ]

            # Birden fazla aday varsa semantic score
            # ile en uygun olanı seç
            candidate_indices = [
                topic_names.index(topic)
                for topic in candidates
            ]

            best_candidate_index = max(
                candidate_indices,
                key=lambda i: semantic_scores[
                    row_index, i
                ]
            )

            final_topics.append(
                topic_names[best_candidate_index]
            )

            final_scores.append(
                float(
                    semantic_scores[
                        row_index,
                        best_candidate_index
                    ]
                )
            )

            detection_methods.append(
                "keyword+semantic"
            )

            continue

        # ---------------------------------------
        # 2. SEMANTIC KONTROL
        # ---------------------------------------

        scores = semantic_scores[row_index]

        sorted_indices = np.argsort(
            scores
        )[::-1]

        best_index = sorted_indices[0]
        second_index = sorted_indices[1]

        best_score = scores[best_index]
        second_score = scores[second_index]

        margin = (
            best_score - second_score
        )

        # Emin değilsek konu atama
        if (
            best_score < MIN_SEMANTIC_SCORE
            or margin < MIN_MARGIN
        ):

            final_topics.append(
                "General / Other"
            )

            final_scores.append(
                float(best_score)
            )

            detection_methods.append(
                "other"
            )

        else:

            final_topics.append(
                topic_names[best_index]
            )

            final_scores.append(
                float(best_score)
            )

            detection_methods.append(
                "semantic"
            )

    out["topic"] = final_topics

    out["topic_confidence"] = [
        round(x, 4)
        for x in final_scores
    ]

    out["topic_method"] = (
        detection_methods
    )

    return out