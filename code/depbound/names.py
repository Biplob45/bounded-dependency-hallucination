"""Package-name normalisation (PEP 503) and a compact sorted-array name index.

The index answers is_prefix(u) and is_name(u) in O(log n) with ~40 bytes/name, so the
full PyPI index (~1M names) fits easily in Colab memory (no dict-of-dict trie needed)."""
import bisect, gzip, json, re

_SEP = re.compile(r"[-_.]+")
NAME_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789-")


def normalize(name: str) -> str:
    """PEP 503 normalisation: lowercase, runs of -, _ or . become a single '-'."""
    return _SEP.sub("-", name).lower()


def norm_char_step(prefix_norm: str, ch: str):
    """Incrementally normalise one raw character appended to an already-normalised prefix.
    Returns the new normalised prefix, or None if ch cannot occur inside a name."""
    if ch in "-_.":
        if prefix_norm == "":
            return None                      # names cannot start with a separator
        return prefix_norm if prefix_norm.endswith("-") else prefix_norm + "-"
    c = ch.lower()
    if c in NAME_CHARS:
        return prefix_norm + c
    return None


class NameIndex:
    """Sorted array of normalised names supporting prefix and membership queries."""

    def __init__(self, names):
        self.names = sorted({normalize(n) for n in names if n})
        self._set = set(self.names)

    def __len__(self):
        return len(self.names)

    def __contains__(self, name):
        return name in self._set

    def is_name(self, u: str) -> bool:
        return u in self._set

    def is_prefix(self, u: str) -> bool:
        """True iff some indexed name starts with u (u itself counts)."""
        i = bisect.bisect_left(self.names, u)
        return i < len(self.names) and self.names[i].startswith(u)

    def extensions(self, u: str, limit=None):
        i = bisect.bisect_left(self.names, u)
        out = []
        while i < len(self.names) and self.names[i].startswith(u):
            out.append(self.names[i]); i += 1
            if limit and len(out) >= limit:
                break
        return out

    def count_extensions(self, u: str, cap=2):
        """Number of names extending u, capped (cap=2 is enough for uniqueness tests)."""
        return len(self.extensions(u, limit=cap))

    def uniqueness_point(self, name: str):
        """Shortest prefix w of `name` such that `name` is the only indexed name extending w.
        Returns None if name has an indexed proper extension (never unique)."""
        for k in range(1, len(name) + 1):
            if self.count_extensions(name[:k], cap=2) == 1:
                return name[:k]
        return None

    def union(self, extra):
        return NameIndex(list(self.names) + [normalize(x) for x in extra])

    def save(self, path):
        with gzip.open(path, "wt") as f:
            f.write("\n".join(self.names))

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt") as f:
            return cls(f.read().split("\n"))


def load_pypi_simple(path):
    """Load names from the PyPI Simple API JSON (Accept: application/vnd.pypi.simple.v1+json)."""
    d = json.load(open(path))
    return [p["name"] for p in d["projects"]]
