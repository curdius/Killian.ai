"""Local recovery briefing: LangChain/Ollama -> Kokoro -> 24 kHz WAV.

Heavy dependencies are imported lazily, so the rest of the dashboard can run
without the audio stack. Nothing is written to disk by this module.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from threading import RLock
from typing import Any


@dataclass(frozen=True)
class RecoveryAudio:
    text: str
    wav: bytes
    source: str


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) and result >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _duration(minutes: int) -> str:
    hours, mins = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if mins or not hours:
        parts.append(f"{mins} minute" + ("s" if mins != 1 else ""))
    return " and ".join(parts)


def _quantity(value: int, unit: str) -> str:
    return f"{value} {unit}" + ("s" if value != 1 else "")


def _delta(current: float, previous: Any, unit: str, comparison: str) -> str:
    old = _num(previous)
    if old is None:
        return f"No reading is available for {comparison}."
    difference = round((current - old) / 60) if unit == "duration" else round(current - old)
    if not difference:
        return f"That is the same as {comparison}."
    amount = _duration(abs(difference)) if unit == "duration" else _quantity(abs(difference), unit)
    direction = ("longer" if difference > 0 else "shorter") if unit == "duration" else ("higher" if difference > 0 else "lower")
    return f"That is {amount} {direction} than {comparison}."


# Build verified factual sentences in Python before invoking the language model.
def briefing_facts(health: dict[str, Any], *, today: date | None = None) -> list[str]:
    """Build factual sentences using unrounded numeric data, not LLM arithmetic."""
    today = today or date.today()
    day = date.fromisoformat(health["date"])
    current = health.get("numbers", {})
    previous = health.get("previous_numbers", {})
    when = "today" if day == today else f"on {day.day} {day.strftime('%B %Y')}"
    comparison = "yesterday" if day == today else "the previous day"
    sentences: list[str] = []
    for field, label, unit in (
        ("rhr", f"Your resting heart rate {when}", "beat"),
        ("hrv", "Your overnight heart rate variability", "millisecond"),
        ("sleep_score", "Your sleep score", "point"),
        ("sleep_duration", "Your total sleep time", "duration"),
    ):
        value = _num(current.get(field))
        if value is None:
            sentences.append(f"{label} is unavailable.")
            continue
        if field == "rhr":
            display = _quantity(round(value), unit) + " per minute"
        elif field == "sleep_score":
            display = f"{round(value)} out of 100"
        elif field == "sleep_duration":
            display = _duration(round(value / 60))
        else:
            display = _quantity(round(value), unit)
        change = _delta(value, previous.get(field), unit, comparison)
        # The RHR comparison is a rate, not a count of beats.
        if field == "rhr":
            change = re.sub(r"\b(beats?) (higher|lower)\b", r"\1 per minute \2", change)
        sentences.append(f"{label} was {display}. {change}")
    vo2 = _num(health.get("vo2"))
    old_vo2 = _num(health.get("previous_vo2"))
    if vo2 is None:
        sentences.append("Your running maximum oxygen uptake estimate is unavailable.")
    else:
        still = "still " if old_vo2 is not None and round(vo2, 1) == round(old_vo2, 1) else ""
        sentences.append(f"Your latest running maximum oxygen uptake estimate was {still}{vo2:.1f}.")
    return sentences


# Expand compact units and workout notation for speech synthesis only.
def spoken_text(text: str) -> str:
    """Expand known training shorthand only for speech synthesis.

    Keep unknown words intact: guessing expansions could change the facts.
    This is intentionally deterministic and does not call the language model.
    """
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s*[-*•]\s+", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    # Compound units first, before individual units or abbreviations.
    rules = [
        (r"\bml\s*/\s*kg\s*/\s*min\b", "milliliters per kilogram per minute"),
        (r"\bmin\s*/\s*km\b", "minutes per kilometer"),
        (r"\bkm\s*/\s*h(?:r)?\b|\bkph\b|\bkmh\b", "kilometers per hour"),
        (r"\bm\s*/\s*h(?:r)?\b", "meters per hour"),
        (r"\bVO[2₂]\s*-?\s*max\b|\bV\s+O\s+two\s+max\b", "maximum oxygen uptake"),
        (r"\bVO[2₂]\b", "oxygen uptake"),
        (r"\bHRV\b|\bH\s+R\s+V\b", "heart rate variability"),
        (r"\bRHR\b", "resting heart rate"),
        (r"\b(?:avg|average)\.?[ \t]*HR\b|\bHR\s+avg\b", "average heart rate"),
        (r"\bHR\s*max\b|\bmax\s+HR\b", "maximum heart rate"),
        (r"(?<!\d)(?<!\d )\bHR\b", "heart rate"),
        (r"\bREM\b", "rapid eye movement"),
        (r"\bSpO[2₂]\b", "blood oxygen saturation"),
        (r"\bLTHR\b", "lactate threshold heart rate"),
        (r"\bEPOC\b", "excess post-exercise oxygen consumption"),
        (r"\bTSS\b", "training stress score"),
        (r"\bRPE\b", "rating of perceived exertion"),
        (r"\bDOMS\b", "delayed onset muscle soreness"),
        (r"\bFTP\b", "functional threshold power"),
        (r"\bLT[12]\b", lambda m: "lactate threshold " + m[0][-1]),
        (r"\bVT[12]\b", lambda m: "ventilatory threshold " + m[0][-1]),
        (r"\bZ\s*([1-5])\b", r"zone \1"),
        (r"\bavg\.?(?!\w)", "average"),
        (r"\bapprox\.?(?!\w)", "approximately"),
        (r"\bvs\.?(?!\w)", "compared with"),
        (r"\be\.g\.(?!\w)", "for example"),
        (r"\bi\.e\.(?!\w)", "that is"),
        (r"\betc\.?(?!\w)", "and so on"),
        (r"\bbpm\b", "beats per minute"),
        (r"\bbrpm\b", "breaths per minute"),
        (r"\bD\s*\+(?!\w)", "elevation gain"),
        (r"\bD\s*[-−](?!\w)", "elevation loss"),
    ]
    # Numeric elevation shorthand uses meters by the application's convention.
    text = re.sub(r"(?<=\d)\s*m\s*D\s*\+", " meters of elevation gain", text, flags=re.I)
    text = re.sub(r"(?<=\d)\s*m\s*D\s*[-−]", " meters of elevation loss", text, flags=re.I)
    text = re.sub(r"(?<=\d)\s*D\s*\+", " meters of elevation gain", text, flags=re.I)
    text = re.sub(r"(?<=\d)\s*D\s*[-−]", " meters of elevation loss", text, flags=re.I)
    # Convert common interval notation before interpreting minute symbols.
    text = re.sub(r"(\d+)\s*[x×]\s*(?=\d)", r"\1 repetitions of ", text, flags=re.I)
    text = re.sub(r"(\d+)\s*(?:''|″|\")", r"\1 seconds", text)
    text = re.sub(r"(\d+)\s*['′]", r"\1 minutes", text)
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text, flags=re.I)
    # Numeric units, including compact strings such as 7h30m and 7d.
    text = re.sub(r"(\d+)\s*h\s*(\d+)\s*m(?:in)?\b", lambda m: _quantity(int(m[1]), "hour") + " and " + _quantity(int(m[2]), "minute"), text, flags=re.I)
    text = re.sub(r"(\d+)\s*d\s+(?=(?:average|baseline|trend|window)\b)", r"\1-day ", text, flags=re.I)
    units = {"ms": "millisecond", "km": "kilometer", "mi": "mile", "kg": "kilogram",
             "ml": "milliliter", "m": "meter", "h": "hour", "hr": "hour", "hrs": "hour",
             "min": "minute", "mins": "minute", "s": "second", "sec": "second", "secs": "second",
             "d": "day", "wk": "week", "wks": "week", "pts": "point", "pt": "point", "kcal": "kilocalorie"}
    def unit(match: re.Match) -> str:
        number = match[1]
        word = units[match[2].lower()]
        return number + " " + word + ("" if float(number.replace(",", "")) == 1 else "s")
    text = re.sub(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(" + "|".join(sorted(units, key=len, reverse=True)) + r")(?!\w)", unit, text, flags=re.I)
    text = re.sub(r"(?<=\d)\s*%", " percent", text)
    text = re.sub(r"(?<=\d)\s*°C\b", " degrees Celsius", text, flags=re.I)
    text = re.sub(r"(^|[.!?]\s+|\n)([a-z])", lambda m: m[1] + m[2].upper(), text)
    return text.strip()


# Conservative display-only fallback for English cardinal numbers. The LLM
# should already output digits; normalize explicit quantities if it does not.
_SMALL_NUMBERS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    range(20),
))
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_ONE = "(?:" + "|".join(list(_SMALL_NUMBERS)[1:10]) + ")"
_SMALL = "(?:" + "|".join(sorted(_SMALL_NUMBERS, key=len, reverse=True)) + ")"
_TEN = "(?:" + "|".join(_TENS) + ")"
_UNDER_100 = rf"(?:{_TEN}(?:[- ]{_ONE})?|{_SMALL})"
_UNDER_1000 = rf"(?:{_ONE} hundred(?:(?: and)? {_UNDER_100})?|{_UNDER_100})"
_CARDINAL = rf"(?:{_UNDER_1000} thousand(?:(?: and)? {_UNDER_1000})?|{_UNDER_1000})"
_NUMBER_WORDS = re.compile(
    rf"(?<![\w-]){_CARDINAL}(?: point (?:{_SMALL})(?: {_SMALL})*)?(?![\w-])", re.I
)
_QUANTITY_AFTER = re.compile(
    r"^\s*(?:[- ]day\b|[- ]week\b|beats?\b|bpm\b|milliseconds?\b|ms\b|hours?\b|minutes?\b|seconds?\b|days?\b|weeks?\b|months?\b|points?\b|kilometers?\b|kilometres?\b|km\b|meters?\b|metres?\b|percent\b|sessions?\b|activities\b|workouts?\b|repetitions?\b|intervals?\b|times\b|out of\b|higher\b|lower\b|longer\b|shorter\b)", re.I
)
_QUANTITY_BEFORE = re.compile(r"(?:out of|zone|score of|score was|score is|uptake was|uptake is|VO[2₂] max(?: estimate)?(?: was| is)?|HRV(?: was| is)?|RHR(?: was| is)?|:|/)\s*$", re.I)


# Normalize common spelled-out numbers for the reading experience.
def _number_words_to_digits(text: str) -> str:
    def replace(match: re.Match) -> str:
        words = match[0].lower().replace("-", " ").split()
        # Avoid changing ordinary prose such as 'one of your runs' or 'the one'.
        explicit = (_QUANTITY_AFTER.match(text[match.end():]) or
                    _QUANTITY_BEFORE.search(text[:match.start()]) or
                    len(words) > 1)
        if not explicit:
            return match[0]
        if "point" in words:
            i = words.index("point")
            whole, fraction = words[:i], words[i + 1:]
            if not all(w in _SMALL_NUMBERS and _SMALL_NUMBERS[w] < 10 for w in fraction):
                return match[0]
            decimal = "." + "".join(str(_SMALL_NUMBERS[w]) for w in fraction)
        else:
            whole, decimal = words, ""
        total = group = 0
        for word in whole:
            if word == "and":
                continue
            if word == "hundred":
                group *= 100
            elif word == "thousand":
                total += group * 1000
                group = 0
            else:
                group += _SMALL_NUMBERS.get(word, _TENS.get(word, 0))
        return str(total + group) + decimal
    return _NUMBER_WORDS.sub(replace, text)


# Format the visible transcript separately from the text sent to the speech model.
def display_text(text: str) -> str:
    """Compact familiar training terms for the screen, without changing values.

    Only unambiguous terms and units are shortened. Keep prose, paragraphs,
    comparisons and all other wording unchanged.
    """
    text = _number_words_to_digits(text)
    rules = (
        (r"\b(?:running )?maximum oxygen uptake\b", lambda m: "running VO₂ max" if m[0].lower().startswith("running ") else "VO₂ max"),
        (r"\bresting heart rate\b", "RHR"),
        (r"\bheart rate variability\b", "HRV"),
        (r"\baverage heart rate\b", "avg HR"),
        (r"\bmaximum heart rate\b", "max HR"),
        (r"\bheart rate\b", "HR"),
        (r"\brapid eye movement\b", "REM"),
        (r"\brating of perceived exertion\b", "RPE"),
        (r"\bbeats? per minute\b", "bpm"),
        (r"\bbreaths? per minute\b", "brpm"),
        (r"\bmilliliters? per kilogram per minute\b", "ml/kg/min"),
        (r"\bminutes? per kilometers?\b", "min/km"),
        (r"\bkilometers? per hour\b", "km/h"),
        (r"\bmeters? per hour\b", "m/h"),
        (r"\bmeters? of elevation gain\b", "m D+"),
        (r"\bmeters? of elevation loss\b", "m D−"),
        (r"\bzone\s+([1-5])\b", r"Z\1"),
        (r"(?<=\d)\s+milliseconds?\b", " ms"),
        (r"(?<=\d)\s+kilometers?\b", " km"),
        (r"(?<=\d)\s+meters?\b", " m"),
        (r"(?<=\d)\s+hours?\s+and\s+(\d+)\s+minutes?\b", r"h \1min"),
        (r"(?<=\d)\s+hours?\b", "h"),
        (r"(?<=\d)\s+minutes?\b", " min"),
        (r"(?<=\d)\s+seconds?\b", " sec"),
        (r"(?<=\d)\s+percent\b", "%"),
        (r"\baverage\b", "avg"),
    )
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text, flags=re.I)
    return text.strip()


def _speech_text(text: str) -> str:
    return spoken_text(text)


# Own the lazily loaded Ollama client, Kokoro pipeline and bounded in-memory audio cache.
class RecoveryNarrator:
    """Generate a short local briefing and synthesize it, with a bounded RAM cache."""

    def __init__(self, model: str | None = None, voice: str | None = None, cache_size: int = 16):
        self.model = model or os.environ.get("RECOVERY_LLM_MODEL", "ministral-3:8b")
        self.voice = voice or os.environ.get("RECOVERY_TTS_VOICE", "af_heart")
        self.cache_size = max(1, cache_size)
        self._cache: OrderedDict[str, RecoveryAudio] = OrderedDict()
        self._cache_day: date | None = None
        self._lock = RLock()
        self._pipeline = None
        self._llm = None

    def _generate_text(self, facts: list[str]) -> tuple[str, str]:
        from langchain_ollama import ChatOllama

        if self._llm is None:
            self._llm = ChatOllama(model=self.model, base_url="http://127.0.0.1:11434",
                                   temperature=0, num_ctx=2048, num_predict=400,
                                   keep_alive=0, reasoning=False,
                                   client_kwargs={"timeout": 120.0})
        # Give the LLM precomputed facts; permit only a short opening/closing
        # and whitespace changes around the verified sentences. This deliberate
        # guardrail prevents it reversing a delta or inventing health advice.
        system = ("You are a voice assistant preparing a short daily recovery report. "
                  "Return only plain English, with no abbreviations or shorthand. Preserve all digits exactly as supplied. Include each supplied factual sentence "
                  "verbatim, in the supplied order. You may optionally start with "
                  "'Here is your recovery update.' or 'Here is your recovery briefing.' "
                  "Do not add advice, conclusions, markdown, or other claims.")
        # Prevent optional LangSmith tracing from exporting personal metrics.
        from langsmith import tracing_context
        with tracing_context(enabled=False):
            response = self._llm.invoke([("system", system), ("human", json.dumps(facts, ensure_ascii=False))])
        content = response.content
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content
                               if isinstance(part, dict) and part.get("type") == "text")
        canonical = " ".join(facts)
        text = " ".join(content.split()) if isinstance(content, str) else ""
        allowed = (canonical, "Here is your recovery update. " + canonical,
                   "Here is your recovery briefing. " + canonical)
        if text not in allowed:
            return canonical, "verified-template"
        return text, "ministral"

    def _synthesize(self, text: str) -> bytes:
        import numpy as np
        import soundfile as sf
        from kokoro import KPipeline

        if self._pipeline is None:
            # CPU is the conservative choice on Apple Silicon; the small model
            # is loaded once. Kokoro's first use downloads its public weights.
            lang = self.voice[0] if self.voice and self.voice[0] in ("a", "b") else "a"
            self._pipeline = KPipeline(lang_code=lang, device="cpu")
        chunks = []
        for _, _, audio in self._pipeline(_speech_text(text), voice=self.voice, speed=1.0):
            if audio is None:
                continue
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio.size:
                chunks.append(audio)
                chunks.append(np.zeros(2400, dtype=np.float32))
        if not chunks:
            raise RuntimeError("Kokoro did not generate any audio")
        output = io.BytesIO()
        sf.write(output, np.concatenate(chunks), 24000, format="WAV", subtype="PCM_16")
        return output.getvalue()

    def speak_text(self, text: str, *, account: str, day: str) -> RecoveryAudio:
        """Speak existing text directly; never invoke the language model."""
        if not isinstance(text, str) or not text.strip() or len(text) > 10000:
            raise ValueError("Invalid speech text")
        today = date.today()
        key = sha256(json.dumps(["killian-speech-v4", account, day, self.voice, text],
                                ensure_ascii=False).encode()).hexdigest()
        with self._lock:
            if self._cache_day != today:
                self._cache.clear()
                self._cache_day = today
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            result = RecoveryAudio(text, self._synthesize(text), "existing-analysis")
            self._cache[key] = result
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return result

    def generate_audio(self, health: dict[str, Any], *, account: str) -> RecoveryAudio:
        today = date.today()
        facts = briefing_facts(health, today=today)
        # Changing metrics, selected day, voice or model invalidates the audio.
        key = sha256(json.dumps(["recovery-speech-v4", account, health["date"], self.model, self.voice, facts],
                                ensure_ascii=False).encode()).hexdigest()
        with self._lock:
            if self._cache_day != today:
                self._cache.clear()
                self._cache_day = today
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            text, source = self._generate_text(facts)
            # Keep the verified full wording for audio; shorten only the visible transcript.
            result = RecoveryAudio(display_text(text), self._synthesize(text), source)
            self._cache[key] = result
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return result
