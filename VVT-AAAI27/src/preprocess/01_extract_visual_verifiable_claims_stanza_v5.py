#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract source-side visual-verifiable claims for multimodal machine translation.

v5 = strict-precision Stanza dependency extractor.
Goal: source sentence -> compact claims that can be checked by an image verifier.
Claim types: entity, color, quantity, relation, action.

Design principle:
  - This is NOT the final visual evidence.
  - It only builds a clean source-side candidate space for later image verification.
  - Rules favor photo-grounded claims and avoid abstract/news/time/event phrases.

Example:
  A surfer rests on his surfboard.
  -> entity: surfer
  -> entity: surfboard
  -> relation: surfer on surfboard
  -> action: surfer rests on surfboard
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def norm_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    s = s.replace(" ,", ",").replace(" .", ".").replace(" ;", ";").replace(" :", ":")
    s = s.replace(" n't", "n't").replace(" 's", "'s").replace(" ’s", "’s")
    return s


def safe_lower(s: Optional[str]) -> str:
    return (s or "").strip().lower()


# Real colors and visually checkable surface/style attributes.
COLOR_LEMMAS: Set[str] = {
    "black", "white", "red", "blue", "green", "yellow", "brown", "gray", "grey", "orange",
    "purple", "pink", "violet", "beige", "tan", "gold", "golden", "silver", "blond", "blonde",
    "dark", "light", "bright", "pale", "navy", "maroon", "turquoise", "teal", "khaki",
    "striped", "stripy", "spotted", "dotted", "checkered", "checked", "plaid", "patterned",
    "colorful", "colourful", "multicolored", "multi-colored", "transparent", "shiny",
}

NUMBER_WORDS: Set[str] = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "couple", "few", "several", "many", "multiple", "both", "single", "pair", "group",
}

ORDINAL_WORDS: Set[str] = {
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "last", "next", "previous", "former", "latter",
}

MONTH_WORDS: Set[str] = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday",
}

# Abstract/time/event words frequently produced by news-like captions.
ABSTRACT_STOP_NOUNS: Set[str] = {
    "time", "year", "month", "week", "day", "today", "tomorrow", "yesterday", "morning", "evening",
    "night", "history", "quality", "sense", "illness", "disease", "design", "appearance", "collection",
    "relationship", "speech", "conference", "premiere", "event", "award", "awards", "birthday", "goal",
    "match", "game", "season", "team", "club", "league", "career", "life", "way", "part", "role", "story",
    "news", "photo", "picture", "image", "shot", "close", "closeup", "close-up", "real", "moment",
    "february", "rhythm", "blues", "music", "song", "album", "speech", "statement", "campaign",
    "relationship", "partner", "government", "country", "city", "nation", "state", "company", "brand",
    "report", "meeting", "ceremony", "interview", "program", "episode", "film", "movie", "show",
    "quarter", "victory", "relay", "suicide", "stuff", "look", "point", "favorite", "favourite",
    "soup", "caldo", "winter", "bomber", "dunk", "race", "contest", "score", "title", "rank",
    "premier", "final", "semifinal", "quarterfinal", "mission", "effort", "issue", "case", "fact",
}

# Broad concrete nouns. This is intentionally not a translation-ambiguity lexicon;
# it is a photo-grounding prior to keep Stanza extraction from becoming abstract IE.
CONCRETE_ENTITY_LEMMAS: Set[str] = {
    # humans / roles
    "person", "people", "man", "woman", "boy", "girl", "child", "kid", "baby", "adult", "teenager",
    "player", "athlete", "footballer", "basketball", "surfer", "skier", "snowboarder", "skateboarder",
    "golfer", "rider", "runner", "cyclist", "biker", "swimmer", "boxer", "fighter", "guard", "officer",
    "police", "soldier", "worker", "chef", "cook", "waiter", "student", "teacher", "doctor", "nurse",
    "actor", "actress", "model", "singer", "artist", "musician", "dancer", "performer", "speaker",
    "politician", "delegate", "guest", "fan", "crowd", "couple", "family", "group",
    # body parts
    "hand", "hands", "face", "head", "hair", "eye", "eyes", "arm", "arms", "leg", "legs", "foot", "feet",
    "mouth", "back", "shoulder", "figure",
    # clothing/accessories
    "shirt", "t-shirt", "tee", "dress", "gown", "coat", "jacket", "suit", "uniform", "jersey",
    "pants", "trousers", "jeans", "shorts", "skirt", "shoe", "shoes", "boot", "boots", "hat", "cap",
    "helmet", "glove", "gloves", "tie", "scarf", "mask", "glasses", "sunglasses", "bag", "backpack",
    "watch", "ring", "necklace",
    # animals
    "dog", "cat", "horse", "bird", "cow", "sheep", "goat", "elephant", "zebra", "giraffe", "bear",
    "fish", "duck", "chicken", "animal", "pet",
    # vehicles / sports equipment
    "car", "bus", "truck", "train", "bicycle", "bike", "motorcycle", "boat", "airplane", "plane",
    "surfboard", "skateboard", "snowboard", "ski", "ball", "racket", "bat", "helmet", "goalpost",
    "umbrella", "kite", "frisbee", "board", "phone", "camera", "microphone", "guitar", "drum",
    # scene objects
    "table", "chair", "bench", "bed", "couch", "sofa", "desk", "door", "window", "wall", "floor", "room",
    "house", "building", "hotel", "street", "road", "sidewalk", "beach", "stadium", "field", "court", "trail",
    "water", "snow", "grass", "tree", "flower", "plant", "mountain", "river", "lake", "ocean", "sky",
    "sign", "poster", "banner", "flag", "fence", "bridge", "stage", "nest", "egg", "food", "plate", "bottle",
    "cup", "glass", "bowl", "book", "newspaper", "box", "bag", "toy", "computer", "laptop",
}

VISUAL_VERB_LEMMAS: Set[str] = {
    "stand", "sit", "lie", "lay", "rest", "pose", "crouch", "kneel", "lean", "hang",
    "walk", "run", "jump", "climb", "swim", "ski", "surf", "skate", "snowboard", "ride", "cycle",
    "hold", "carry", "wear", "dress", "put", "wrap", "cover", "touch", "grab", "pull", "push",
    "throw", "catch", "kick", "hit", "shoot", "score", "swing", "serve", "play",
    "eat", "drink", "cook", "cut", "use", "look", "watch", "read", "write", "paint", "draw",
    "smile", "laugh", "cry", "dance", "sing", "perform", "speak", "talk", "point", "wave",
    "hug", "kiss", "hold", "film", "photograph", "picture", "show", "display",
}

BAD_ACTION_OBJECTS: Set[str] = {
    "way", "speech", "birthday", "relationship", "collection", "history", "quality", "sense", "illness",
    "appearance", "premiere", "conference", "award", "awards", "season", "career", "goal", "match",
}

VISUAL_PREPOSITIONS: Set[str] = {
    "on", "in", "inside", "outside", "with", "without", "under", "over", "above", "below",
    "behind", "beside", "near", "next", "between", "among", "around", "against", "by", "at", "front",
    "onto", "into", "through", "across", "along", "beneath", "atop", "upon",
}

DETERMINERS_TO_KEEP: Set[str] = {"a", "an", "the"}


def word_id_int(w: Any) -> int:
    try:
        if isinstance(w.id, tuple):
            return int(w.id[0])
        return int(w.id)
    except Exception:
        return -1


def get_words(doc: Any) -> List[Any]:
    words: List[Any] = []
    for sent in doc.sentences:
        words.extend(sent.words)
    return words


def build_indices(words: Sequence[Any]) -> Tuple[Dict[int, Any], Dict[int, List[Any]]]:
    by_id = {word_id_int(w): w for w in words}
    children: Dict[int, List[Any]] = defaultdict(list)
    for w in words:
        h = int(getattr(w, "head", 0) or 0)
        children[h].append(w)
    return by_id, children


def lemma(w: Any) -> str:
    return safe_lower(getattr(w, "lemma", None) or getattr(w, "text", ""))


def text(w: Any) -> str:
    return getattr(w, "text", "") or ""


def upos(w: Any) -> str:
    return getattr(w, "upos", "") or ""


def deprel(w: Any) -> str:
    return (getattr(w, "deprel", "") or "").split(":")[0]


def feats(w: Any) -> str:
    return getattr(w, "feats", "") or ""


def is_punct_or_space_token(tok: str) -> bool:
    return not tok or bool(re.fullmatch(r"[\W_]+", tok))


def is_number_token(tok: str) -> bool:
    t = tok.lower()
    return bool(re.fullmatch(r"\d+", t)) or t in NUMBER_WORDS


def is_ordinal_token(tok: str) -> bool:
    t = tok.lower()
    if t in ORDINAL_WORDS:
        return True
    return bool(re.fullmatch(r"\d+(st|nd|rd|th)", t))


def is_month_or_time_word(lm: str) -> bool:
    return lm in MONTH_WORDS or lm in {"today", "tomorrow", "yesterday", "tonight"}


def is_abstract_noun(lm: str) -> bool:
    return lm in ABSTRACT_STOP_NOUNS or is_month_or_time_word(lm)


def is_concrete_head(w: Any) -> bool:
    """High-precision photo-grounded noun filter.

    Stanza gives syntax, not visual concreteness.  In v5 we therefore do not let
    arbitrary NOUN tokens become visual entities.  A head is accepted only when
    it is in a broad photo-visible inventory and is not a time/event/abstract
    word.  This prevents news-like captions from producing claims such as
    victory, quarter, relationship, birthday, history, or award.
    """
    lm = lemma(w)
    if is_abstract_noun(lm):
        return False
    if upos(w) not in {"NOUN", "PROPN"}:
        return False
    # Proper names are not reliable visual categories without NER/coreference.
    if upos(w) == "PROPN" and lm not in CONCRETE_ENTITY_LEMMAS:
        return False
    return lm in CONCRETE_ENTITY_LEMMAS


def is_standalone_modifier(w: Any, by_id: Dict[int, Any]) -> bool:
    """Avoid duplicate pseudo-entities from compounds/modifiers.

    Example: in "black lace gown", keep "black lace gown" and "gown", but do
    not separately ask whether "lace" is visible.  In "basketball shooting
    guard", keep the role phrase rather than separate "basketball"/"shooting".
    """
    rel = deprel(w)
    if rel not in {"compound", "amod", "nummod"}:
        return False
    parent = by_id.get(int(getattr(w, "head", 0) or 0))
    if parent is None:
        return False
    return is_concrete_head(parent)

def has_visual_modifier(w: Any, children: Dict[int, List[Any]]) -> bool:
    wid = word_id_int(w)
    for ch in children.get(wid, []):
        if deprel(ch) in {"amod", "compound"} and lemma(ch) in COLOR_LEMMAS:
            return True
        if deprel(ch) == "nummod" and not is_ordinal_token(text(ch)):
            return True
    return False


def token_span(indices: Iterable[int], by_id: Dict[int, Any]) -> str:
    toks = []
    for i in sorted(set(indices)):
        w = by_id.get(i)
        if not w:
            continue
        t = text(w)
        if not t:
            continue
        toks.append(t)
    return norm_text(" ".join(toks))


def noun_phrase(head: Any, by_id: Dict[int, Any], children: Dict[int, List[Any]], *, keep_possessive: bool = False) -> Tuple[str, List[int]]:
    """Build a compact NP around a noun head."""
    hid = word_id_int(head)
    ids = {hid}
    for ch in children.get(hid, []):
        rel = deprel(ch)
        lm = lemma(ch)
        if rel == "det" and safe_lower(text(ch)) in DETERMINERS_TO_KEEP:
            ids.add(word_id_int(ch))
        elif rel in {"compound", "amod", "nummod"}:
            # keep useful visual modifiers but avoid ordinal/news noise
            if rel == "nummod" and is_ordinal_token(text(ch)):
                continue
            if is_month_or_time_word(lm) or lm in ORDINAL_WORDS:
                continue
            ids.add(word_id_int(ch))
        elif keep_possessive and rel in {"nmod", "nmod:poss"}:
            # usually not needed for visual verification; off by default
            ids.add(word_id_int(ch))
    return token_span(ids, by_id), sorted(ids)


def nearest_subject(verb: Any, by_id: Dict[int, Any], children: Dict[int, List[Any]]) -> Optional[Any]:
    vid = word_id_int(verb)
    for ch in children.get(vid, []):
        rel = deprel(ch)
        if rel in {"nsubj", "nsubj:pass", "csubj"} and is_concrete_head(ch):
            return ch
    # try parent verb if this is xcomp/acl/conj
    head_id = int(getattr(verb, "head", 0) or 0)
    parent = by_id.get(head_id)
    if parent is not None and upos(parent) in {"VERB", "AUX"}:
        for ch in children.get(word_id_int(parent), []):
            rel = deprel(ch)
            if rel in {"nsubj", "nsubj:pass", "csubj"} and is_concrete_head(ch):
                return ch
    return None


def direct_objects(verb: Any, children: Dict[int, List[Any]]) -> List[Any]:
    outs = []
    for ch in children.get(word_id_int(verb), []):
        if deprel(ch) in {"obj", "iobj", "obl", "xcomp"} and is_concrete_head(ch):
            outs.append(ch)
    return outs


def case_preposition(noun: Any, children: Dict[int, List[Any]]) -> Optional[str]:
    parts: List[str] = []
    for ch in sorted(children.get(word_id_int(noun), []), key=word_id_int):
        if deprel(ch) == "case":
            parts.append(lemma(ch) or safe_lower(text(ch)))
        elif deprel(ch) in {"fixed", "compound"} and parts:
            parts.append(lemma(ch) or safe_lower(text(ch)))
    if not parts:
        return None
    prep = " ".join(parts).strip()
    # normalize common multiword items
    prep = prep.replace("in front of", "in front of")
    first = prep.split()[0]
    if prep in {"in front of", "next to"} or first in VISUAL_PREPOSITIONS:
        return prep
    return None


def add_claim(claims: List[Dict[str, Any]], seen: Set[Tuple[str, str]], claim: Dict[str, Any]) -> None:
    ctype = claim.get("type", "")
    span = norm_text(claim.get("text_span", ""))
    if not span or len(span) < 2:
        return
    if is_punct_or_space_token(span):
        return
    key = (ctype, span.lower())
    if key in seen:
        return
    claim["text_span"] = span
    seen.add(key)
    claims.append(claim)


def make_entity_query(span: str) -> str:
    cleaned = re.sub(r"^(a|an|the)\s+", "", span.strip(), flags=re.I)
    return f"Is there a visible {cleaned} in the image?"


def make_color_query(span: str, color: str) -> str:
    cleaned = re.sub(r"^(a|an|the)\s+", "", span.strip(), flags=re.I)
    return f"Is the visible {cleaned} {color}?"


def make_quantity_query(q: str, obj: str) -> str:
    obj2 = re.sub(r"^(a|an|the)\s+", "", obj.strip(), flags=re.I)
    return f"How many {obj2} are visible in the image? Expected count or quantity: {q}."


def make_relation_query(left: str, prep: str, right: str) -> str:
    left2 = re.sub(r"^(a|an|the)\s+", "", left.strip(), flags=re.I)
    right2 = re.sub(r"^(a|an|the)\s+", "", right.strip(), flags=re.I)
    return f"Is the {left2} {prep} the {right2} in the image?"


def make_action_query(span: str) -> str:
    return f"Is {span} visible in the image?"


def extract_claims(src_text: str, nlp: Any, max_claims: int = 12, drop_generic_person: bool = False) -> Dict[str, Any]:
    doc = nlp(src_text)
    words = get_words(doc)
    by_id, children = build_indices(words)
    claims: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()

    # 1) Entity claims.
    for w in words:
        if not is_concrete_head(w):
            continue
        lm = lemma(w)
        if is_standalone_modifier(w, by_id):
            continue
        if lm in {"person", "people"} or (drop_generic_person and lm in {"person", "people", "man", "woman"}):
            # Generic person/people dominates M3-style captions and rarely helps ambiguity resolution.
            # Keep specific roles such as surfer, actor, guard, player, child, etc.
            continue
        span, ids = noun_phrase(w, by_id, children)
        if not span:
            continue
        # Avoid obvious abstract compound phrases.
        span_l = span.lower()
        if any(bad in span_l.split() for bad in ABSTRACT_STOP_NOUNS if bad not in CONCRETE_ENTITY_LEMMAS):
            continue
        if len(span_l.split()) > 5:
            continue
        add_claim(claims, seen, {
            "type": "entity",
            "text_span": span,
            "head_text": text(w),
            "head_lemma": lm,
            "source_word_ids": ids,
            "visual_query": make_entity_query(span),
            "rule": "concrete_noun_phrase",
            "confidence": 0.72 if lm in CONCRETE_ENTITY_LEMMAS else 0.55,
        })

    # 2) Color / visual surface attribute claims.
    for w in words:
        # amod color: white shirt / black hat
        if deprel(w) == "amod" and lemma(w) in COLOR_LEMMAS:
            head = by_id.get(int(getattr(w, "head", 0) or 0))
            if head is not None and is_concrete_head(head):
                span, ids = noun_phrase(head, by_id, children)
                if span:
                    add_claim(claims, seen, {
                        "type": "color",
                        "text_span": span,
                        "attribute": lemma(w),
                        "head_text": text(head),
                        "head_lemma": lemma(head),
                        "source_word_ids": ids,
                        "visual_query": make_color_query(span, lemma(w)),
                        "rule": "amod_color_attribute",
                        "confidence": 0.88,
                    })
        # copular color: shirt is white
        if upos(w) == "ADJ" and lemma(w) in COLOR_LEMMAS:
            wid = word_id_int(w)
            has_cop = any(deprel(ch) == "cop" for ch in children.get(wid, []))
            subj = None
            for ch in children.get(wid, []):
                if deprel(ch) in {"nsubj", "nsubj:pass"} and is_concrete_head(ch):
                    subj = ch
                    break
            if has_cop and subj is not None:
                span, ids = noun_phrase(subj, by_id, children)
                add_claim(claims, seen, {
                    "type": "color",
                    "text_span": span,
                    "attribute": lemma(w),
                    "head_text": text(subj),
                    "head_lemma": lemma(subj),
                    "source_word_ids": ids + [wid],
                    "visual_query": make_color_query(span, lemma(w)),
                    "rule": "copular_color_attribute",
                    "confidence": 0.86,
                })

    # 3) Quantity claims: two men, several dogs. Exclude ordinal and age/time.
    for w in words:
        if deprel(w) == "nummod" or (upos(w) == "NUM"):
            if is_ordinal_token(text(w)):
                continue
            head = by_id.get(int(getattr(w, "head", 0) or 0))
            if head is None or not is_concrete_head(head):
                continue
            if lemma(head) in {"year", "age"}:
                continue
            q = safe_lower(text(w))
            span, ids = noun_phrase(head, by_id, children)
            add_claim(claims, seen, {
                "type": "quantity",
                "text_span": span,
                "quantity": q,
                "head_text": text(head),
                "head_lemma": lemma(head),
                "source_word_ids": ids + [word_id_int(w)],
                "visual_query": make_quantity_query(q, span),
                "rule": "nummod_cardinal",
                "confidence": 0.84,
            })
        elif lemma(w) in NUMBER_WORDS and deprel(w) in {"amod", "det"}:
            head = by_id.get(int(getattr(w, "head", 0) or 0))
            if head is not None and is_concrete_head(head):
                q = lemma(w)
                span, ids = noun_phrase(head, by_id, children)
                add_claim(claims, seen, {
                    "type": "quantity",
                    "text_span": span,
                    "quantity": q,
                    "head_text": text(head),
                    "head_lemma": lemma(head),
                    "source_word_ids": ids + [word_id_int(w)],
                    "visual_query": make_quantity_query(q, span),
                    "rule": "quantity_word_modifier",
                    "confidence": 0.78,
                })

    # 4) Spatial/contact relation claims: noun/prep/noun or subject/verb/prep/noun.
    for w in words:
        if upos(w) not in {"NOUN", "PROPN", "PRON"} or not is_concrete_head(w):
            continue
        prep = case_preposition(w, children)
        if not prep:
            continue
        head = by_id.get(int(getattr(w, "head", 0) or 0))
        if head is None:
            continue
        right_span, right_ids = noun_phrase(w, by_id, children)
        if not right_span:
            continue
        left_word = None
        rule = ""
        # noun relation: man with hat, hat on head
        if is_concrete_head(head):
            left_word = head
            rule = "noun_prepositional_relation"
        # verb relation: surfer rests on surfboard -> surfer on surfboard
        elif upos(head) in {"VERB", "AUX"}:
            subj = nearest_subject(head, by_id, children)
            if subj is not None:
                left_word = subj
                rule = "verb_oblique_spatial_relation"
        if left_word is None:
            continue
        left_span, left_ids = noun_phrase(left_word, by_id, children)
        if not left_span or left_span.lower() == right_span.lower():
            continue
        # avoid abstract source or bad object
        if lemma(w) in BAD_ACTION_OBJECTS or lemma(left_word) in BAD_ACTION_OBJECTS:
            continue
        rel_span = norm_text(f"{left_span} {prep} {right_span}")
        if len(rel_span.split()) > 9:
            continue
        add_claim(claims, seen, {
            "type": "relation",
            "text_span": rel_span,
            "left": left_span,
            "relation": prep,
            "right": right_span,
            "source_word_ids": sorted(set(left_ids + right_ids + [word_id_int(w)])),
            "visual_query": make_relation_query(left_span, prep, right_span),
            "rule": rule,
            "confidence": 0.82,
        })

    # 5) Action claims: visual verb + concrete subject/object/oblique.
    for w in words:
        if upos(w) != "VERB":
            continue
        vl = lemma(w)
        if vl not in VISUAL_VERB_LEMMAS:
            continue
        subj = nearest_subject(w, by_id, children)
        if subj is None:
            continue
        subj_span, subj_ids = noun_phrase(subj, by_id, children)
        if not subj_span:
            continue
        # collect object or visual oblique; if none, allow intransitive visible action.
        obj_parts: List[Tuple[str, List[int], str]] = []
        bad = False
        for ch in children.get(word_id_int(w), []):
            rel = deprel(ch)
            if rel in {"obj", "iobj"} and is_concrete_head(ch):
                if lemma(ch) in BAD_ACTION_OBJECTS:
                    bad = True
                    continue
                sp, ids = noun_phrase(ch, by_id, children)
                obj_parts.append((sp, ids, rel))
            elif rel == "obl" and is_concrete_head(ch):
                prep = case_preposition(ch, children)
                if prep and (prep.split()[0] in VISUAL_PREPOSITIONS or prep in {"in front of", "next to"}):
                    if lemma(ch) in BAD_ACTION_OBJECTS:
                        continue
                    sp, ids = noun_phrase(ch, by_id, children)
                    obj_parts.append((f"{prep} {sp}", ids, rel))
        if bad and vl in {"push", "bring", "celebrate"}:
            # Blocks cases like "pushes her way", "brought collection", "celebrates birthday".
            continue
        verb_surface = safe_lower(text(w))
        # Avoid auxiliaries / copular-like oddities.
        if verb_surface in {"is", "are", "was", "were", "be", "been", "being", "has", "have", "had"}:
            continue
        obj_text = " ".join([p[0] for p in obj_parts if p[0]])
        action_span = norm_text(f"{subj_span} {verb_surface} {obj_text}".strip())
        if len(action_span.split()) > 9:
            continue
        # Require either an object/oblique or a strongly visible posture/motion verb.
        if not obj_parts and vl not in {"stand", "sit", "lie", "rest", "pose", "walk", "run", "jump", "swim", "ski", "surf", "skate", "dance", "smile", "perform"}:
            continue
        source_ids = subj_ids + [word_id_int(w)]
        for _, ids, _ in obj_parts:
            source_ids.extend(ids)
        add_claim(claims, seen, {
            "type": "action",
            "text_span": action_span,
            "subject": subj_span,
            "verb": vl,
            "object_or_scene": obj_text,
            "source_word_ids": sorted(set(source_ids)),
            "visual_query": make_action_query(action_span),
            "rule": "visual_verb_with_concrete_argument",
            "confidence": 0.80 if obj_parts else 0.70,
        })

    # Rank: color/quantity/relation/action are usually more informative than generic entities.
    rank_order = {"color": 0, "quantity": 1, "relation": 2, "action": 3, "entity": 4}
    claims.sort(key=lambda c: (rank_order.get(c.get("type"), 9), -float(c.get("confidence", 0.0)), len(c.get("text_span", "").split())))
    if max_claims and len(claims) > max_claims:
        claims = claims[:max_claims]

    return {
        "visual_claims": claims,
        "claim_type_counts": dict(Counter(c["type"] for c in claims)),
        "token_count": len(words),
    }


def iter_jsonl(path: str) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            yield i, json.loads(line)


def load_done_ids(path: str, id_field: str) -> Set[str]:
    done: Set[str] = set()
    if not path or not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                sid = str(row.get(id_field) or row.get("sample_id") or row.get("id") or "")
                if sid:
                    done.add(sid)
            except Exception:
                continue
    return done


def init_stanza(stanza_dir: str, lang: str = "en") -> Any:
    import stanza
    processors = "tokenize,pos,lemma,depparse"
    kwargs = dict(lang=lang, processors=processors, dir=stanza_dir, use_gpu=False, verbose=False)
    try:
        return stanza.Pipeline(download_method=None, **kwargs)
    except TypeError:
        # Older stanza versions do not support download_method in Pipeline.
        return stanza.Pipeline(**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--error-output", default="")
    ap.add_argument("--stanza-dir", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--text-field", default="src_text")
    ap.add_argument("--id-field", default="sample_id")
    ap.add_argument("--max-samples", type=int, default=-1)
    ap.add_argument("--max-claims", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--drop-generic-person", action="store_true", help="Drop generic person/people entity claims; keep roles like actor/player/surfer.")
    ap.add_argument("--log-every", type=int, default=500)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    err_path = args.error_output or args.output + ".errors.jsonl"
    os.makedirs(os.path.dirname(err_path) or ".", exist_ok=True)

    log("START v5 strict-precision visual-claim extraction")
    log(f"input={args.input}")
    log(f"output={args.output}")
    log(f"errors={err_path}")
    log(f"stanza_dir={args.stanza_dir}")
    log(f"text_field={args.text_field} id_field={args.id_field} max_samples={args.max_samples} max_claims={args.max_claims}")

    nlp = init_stanza(args.stanza_dir, args.lang)
    done_ids = load_done_ids(args.output, args.id_field) if args.resume else set()
    if done_ids:
        log(f"resume=true done_ids={len(done_ids)}")

    mode = "a" if args.resume else "w"
    stats = Counter()
    type_counts = Counter()
    t0 = time.time()

    with open(args.output, mode, encoding="utf-8") as fout, open(err_path, "a", encoding="utf-8") as ferr:
        for line_no, row in iter_jsonl(args.input):
            if args.max_samples > 0 and stats["seen"] >= args.max_samples:
                break
            sid = str(row.get(args.id_field) or row.get("sample_id") or row.get("id") or f"line{line_no}")
            if sid in done_ids:
                continue
            stats["seen"] += 1
            src = row.get(args.text_field)
            if src is None:
                src = row.get("source") or row.get("src") or row.get("sentence") or row.get("text")
            src = str(src or "").strip()
            if not src:
                stats["empty_text"] += 1
                ferr.write(json.dumps({"line_no": line_no, "sample_id": sid, "error": "empty source text"}, ensure_ascii=False) + "\n")
                continue
            try:
                result = extract_claims(src, nlp, max_claims=args.max_claims, drop_generic_person=args.drop_generic_person)
                claims = result["visual_claims"]
                for c in claims:
                    type_counts[c.get("type", "unknown")] += 1
                if not claims:
                    stats["empty_claim_samples"] += 1
                out = dict(row)
                out["sample_id"] = sid
                out["src_text"] = src
                out["visual_claims"] = claims
                out["claim_type_counts"] = result["claim_type_counts"]
                out["visual_claim_extractor"] = "stanza_visual_claims_v5_strict_precision"
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                stats["ok"] += 1
            except Exception as e:
                stats["fail"] += 1
                ferr.write(json.dumps({"line_no": line_no, "sample_id": sid, "src_text": src, "error": repr(e)}, ensure_ascii=False) + "\n")
            if args.log_every > 0 and stats["seen"] % args.log_every == 0:
                elapsed = time.time() - t0
                log(f"progress seen={stats['seen']} ok={stats['ok']} fail={stats['fail']} empty_claim={stats['empty_claim_samples']} elapsed={elapsed:.1f}s type_counts={dict(type_counts)}")

    elapsed = time.time() - t0
    log("DONE")
    log(f"stats={dict(stats)}")
    log(f"claim_type_counts={dict(type_counts)}")
    log(f"output={args.output}")
    log(f"errors={err_path}")
    log(f"elapsed_seconds={elapsed:.2f}")


if __name__ == "__main__":
    main()
