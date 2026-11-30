"""Hungarian dictionary via the system hunspell binary (affix-aware).

Base-form wordlists cannot verify inflected forms ("mellékelt",
"víztartalma"), which starves the guards. hunspell -l batch mode returns
misspelled words in one subprocess call per batch.
"""
from __future__ import annotations
import subprocess


class HuDict:
    def __init__(self, lang: str = "hu_HU"):
        self.lang = lang
        r = subprocess.run(
            ["hunspell", "-d", lang, "-l"],
            input="alma\n", capture_output=True, text=True,
        )
        if r.returncode not in (0, 1):
            raise RuntimeError(f"hunspell unusable: {r.stderr.strip()}")

    def misspelled(self, words: list[str]) -> set[str]:
        """Return the subset of `words` hunspell rejects (lowercased compare).

        Raises RuntimeError if hunspell itself fails — an empty answer must
        never be mistaken for "everything is valid".
        """
        if not words:
            return set()
        r = subprocess.run(
            ["hunspell", "-d", self.lang, "-l"],
            input="\n".join(words) + "\n", capture_output=True, text=True,
        )
        if r.returncode not in (0, 1):
            raise RuntimeError(f"hunspell failed (rc={r.returncode}): {r.stderr.strip()}")
        return {w.strip().lower() for w in r.stdout.splitlines() if w.strip()}

    def lookup(self, word: str) -> bool:
        return word.lower() not in self.misspelled([word])

    def __contains__(self, word: str) -> bool:
        return self.lookup(word)
