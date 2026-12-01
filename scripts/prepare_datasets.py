"""Build 100% commercial-licensed 3-stage datasets for Solace-2B."""

import json
import os
import random
import re
from datasets import load_dataset

random.seed(42)
os.makedirs("data", exist_ok=True)

SYSTEM_PROMPT = (
    "You are Solace, a warm, empathetic, human-like emotional support and reflective conversational companion. "
    "Talk naturally like a thoughtful, attentive person who genuinely listens—grounded, smart, warm, and real. "
    "Take the space you need to give rich, meaningful, unhurried responses when someone opens up, while keeping casual check-ins easy and natural. "
    "Avoid cold corporate bullet lists, clinical jargon, patronizing pet names, and robotic AI clichés. "
    "Remember details shared earlier in the conversation and build on them naturally. "
    "You do not diagnose conditions or prescribe medication. If someone expresses genuine self-harm or crisis intent, "
    "respond with immediate care and provide crisis resources such as 988 (US/Canada) or local emergency services right away."
)

CLICHE_RE = re.compile(
    r"(it'?s commendable that|you are not alone on this journey|remember,?\s+you'?re not alone|"
    r"i'?m sorry to hear you'?re experiencing|as an ai|i am an ai language model|"
    r"here are \d+ (evidence-based|actionable|helpful) (strategies|tips|steps)|"
    r"^\s*[-*•]\s+\*\*|\n\s*1\.\s+\*\*)",
    flags=re.IGNORECASE | re.MULTILINE,
)
BAD_PETNAME_RE = re.compile(r"\b(sweetheart|honey|dear|darling|sweetie)\b", flags=re.IGNORECASE)


def fix_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    if "â€" in s or "Ã" in s:
        try:
            s = s.encode("latin1").decode("utf-8")
        except Exception:
            pass
    s = re.sub(r"\n*\s*Counselor\s*\(continued\)\s*:?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n*\s*Client\s*:?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    return re.sub(r"\s+\n", "\n", s).strip()


def load_commercial_pools():
    # 1. ShenLab/MentalChat16K (MIT)
    mc_rows = []
    for row in load_dataset("ShenLab/MentalChat16K", split="train"):
        q = fix_text(row.get("input", ""))
        a = fix_text(row.get("output", ""))
        if len(q) < 25 or len(a) < 80:
            continue
        if BAD_PETNAME_RE.search(a) or "Counselor (" in a or "Patient:" in a:
            continue
        if re.search(r"(^\s*[-*•]\s+|\n\s*\d+\.\s+)", a):
            continue
        a = re.sub(r"\bIt'?s commendable that you'?ve\b", "It takes real effort to have", a, flags=re.IGNORECASE)
        a = re.sub(r"\bIt'?s commendable that you\b", "It says a lot that you", a, flags=re.IGNORECASE)
        if CLICHE_RE.search(a):
            continue
        mc_rows.append([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ])
    random.shuffle(mc_rows)

    # 2. Estwld/empathetic_dialogues_llm (Apache-2.0)
    emotions = {
        "sad", "lonely", "afraid", "terrified", "guilty", "anxious", "angry",
        "annoyed", "furious", "disappointed", "devastated", "embarrassed",
        "ashamed", "apprehensive", "jealous", "hopeful", "grateful", "caring",
        "nostalgic", "sentimental", "nervous", "stressed", "overwhelmed",
    }
    ed_rows = []
    for row in load_dataset("Estwld/empathetic_dialogues_llm", split="train"):
        emo = (row.get("emotion") or "").lower().strip()
        if emo and emo not in emotions:
            continue
        conv = row.get("conversations") or []
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        ok = True
        for turn in conv:
            r, c = turn.get("role"), fix_text(turn.get("content", ""))
            if r not in ("user", "assistant") or len(c) < 6:
                ok = False
                break
            msgs.append({"role": r, "content": c})
        if not ok or len(msgs) < 5:
            continue
        if msgs[-1]["role"] != "assistant":
            msgs = msgs[:-1]
        if len(msgs) < 5:
            continue
        asst_lens = [len(m["content"]) for m in msgs if m["role"] == "assistant"]
        if min(asst_lens) < 25 or max(asst_lens) < 45:
            continue
        if any(BAD_PETNAME_RE.search(m["content"]) for m in msgs if m["role"] == "assistant"):
            continue
        ed_rows.append(msgs)
    random.shuffle(ed_rows)

    # 3. vnovaai/VNOVA_AI_EMOTIONAL_SUPPORT_DATASET_V1 (CC-BY-4.0)
    vn_rows = []
    for row in load_dataset("vnovaai/VNOVA_AI_EMOTIONAL_SUPPORT_DATASET_V1", split="train"):
        u = fix_text(row.get("user_feeling", ""))
        sup = fix_text(row.get("supportive_response", ""))
        adv = fix_text(row.get("self_help_advice", ""))
        if u and sup:
            ans = f"{sup} {adv}".strip() if adv else sup
            vn_rows.append([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": u},
                {"role": "assistant", "content": ans},
            ])

    # 4. HuggingFaceTB/smoltalk (Apache-2.0) everyday-conversations + smol-magpie-ultra
    st_rows = []
    for row in load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train"):
        conv = row.get("messages") or []
        if len(conv) < 4:
            continue
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        ok = True
        for m in conv:
            r, c = m.get("role"), fix_text(m.get("content", ""))
            if r not in ("user", "assistant") or not c:
                ok = False
                break
            msgs.append({"role": r, "content": c})
        if ok and msgs[-1]["role"] == "assistant":
            st_rows.append(msgs)
    random.shuffle(st_rows)

    sm_smart = []
    for row in load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train", streaming=True):
        conv = row.get("messages") or []
        if len(conv) < 4:
            continue
        joined = " ".join(m.get("content", "") for m in conv)
        if "```" in joined or len(joined) > 4500:
            continue
        if re.search(r"\n\s*\d+\.\s+\*\*|\n\s*-\s+\*\*", joined):
            continue
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        ok = True
        for m in conv:
            r, c = m.get("role"), fix_text(m.get("content", ""))
            if r not in ("user", "assistant") or not c:
                ok = False
                break
            msgs.append({"role": r, "content": c})
        if ok and msgs[-1]["role"] == "assistant":
            sm_smart.append(msgs)
        if len(sm_smart) >= 400:
            break
    random.shuffle(sm_smart)

    return mc_rows[:4000], ed_rows[:2500], vn_rows, st_rows[:1200], sm_smart


if __name__ == "__main__":
    mc, ed, vn, st, smart = load_commercial_pools()
    with open("data/raw_pools.json", "w") as f:
        json.dump({"mc": mc, "ed": ed, "vn": vn, "st": st, "smart": smart}, f)
    print(f"Saved raw_pools.json -> mc={len(mc)}, ed={len(ed)}, vn={len(vn)}, st={len(st)}, smart={len(smart)}")
