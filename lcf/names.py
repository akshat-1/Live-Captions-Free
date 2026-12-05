"""Which saved name a caption line shows, by the line's start time.

`SpeakerNames` events map diarizer labels to names. Normally a mapping applies to the whole stream
(`valid_from` None), so naming a speaker also names their earlier lines. After the diarizer had to
skip ahead (G2b safeguard) its labels may belong to other people, so mappings then carry
`valid_from`: they apply only to lines starting at or after that time, and earlier lines keep the
names they were shown with.
"""
from __future__ import annotations

WHOLE = float("-inf")


class NameHistory:
    def __init__(self) -> None:
        self.h: dict[str, list[tuple[float, dict[str, str]]]] = {}

    def apply(self, stream: str, names: dict[str, str], valid_from: float | None) -> bool:
        """Record a mapping; True if what is shown may have changed."""
        old = list(self.h.get(stream, []))
        if valid_from is None:
            lst = [(WHOLE, dict(names))]
        else:
            lst = [x for x in old if x[0] < valid_from] + [(float(valid_from), dict(names))]
        self.h[stream] = lst
        return lst != old

    def name(self, stream: str, label: str, t0: float | None = None) -> str | None:
        lst = self.h.get(stream)
        if not lst:
            return None
        if t0 is None:
            return lst[-1][1].get(label)
        cur = None
        for vf, m in lst:
            if vf <= t0 + 1e-6:
                cur = m
        return None if cur is None else cur.get(label)

    def lookup(self, stream: str, label: str, t0: float | None = None) -> tuple[bool, str | None]:
        """(a mapping applies to this time, the name or None)."""
        lst = self.h.get(stream)
        if not lst:
            return False, None
        if t0 is None:
            return True, lst[-1][1].get(label)
        cur = None
        for vf, m in lst:
            if vf <= t0 + 1e-6:
                cur = m
        return (False, None) if cur is None else (True, cur.get(label))

    def latest(self, stream: str) -> dict[str, str]:
        lst = self.h.get(stream)
        return dict(lst[-1][1]) if lst else {}

    def pop(self, stream: str) -> None:
        self.h.pop(stream, None)

    def __contains__(self, stream: str) -> bool:
        return stream in self.h

    def keys(self):
        return list(self.h)
