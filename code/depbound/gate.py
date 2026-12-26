"""Install-time trust gate (paper Sec. VII): the enforcement point between "LLM suggests" and
"package installs".  check() decides on a requirement and *pins* the exact artifact
(version, filename, sha256); install() hands pip a --require-hashes requirement for that pinned
artifact, so the artifact that is checked is the artifact that is installed (the AtomicGate
condition of the TLA+ model).  Every channel (agent tool call, requirements file, transitive
resolution) must be routed through install(); alternate indexes, URLs and VCS specs are refused.

Provenance evidence used here: membership in the trusted index T, first-upload age, release
count, and (optionally) a PEP 740 attestation whose in-toto statement names the pinned file's
sha256.  Note: this reference implementation checks the digest binding of the attestation; it
does NOT verify the Sigstore signature chain (use the `pypi-attestations` library for that)."""
import base64, datetime, json, re, subprocess, sys, tempfile, time, urllib.request
from dataclasses import dataclass, field
from .names import normalize

REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(==\s*([A-Za-z0-9.+!_-]+))?\s*$")


@dataclass
class Decision:
    allowed: bool
    reason: str
    name: str = ""
    version: str = ""
    filename: str = ""
    sha256: str = ""
    attested: bool = False
    timings: dict = field(default_factory=dict)


def _get_json(url, accept=None, timeout=20):
    req = urllib.request.Request(url, headers={"Accept": accept} if accept else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class TrustGate:
    def __init__(self, trusted_index, min_age_days=90, min_releases=2, require_attestation=False,
                 index_url="https://pypi.org"):
        self.T = trusted_index
        self.min_age_days, self.min_releases = min_age_days, min_releases
        self.require_attestation = require_attestation
        self.base = index_url.rstrip("/")

    def check(self, requirement: str, now=None) -> Decision:
        t0 = time.perf_counter()
        m = REQ_RE.match(requirement)
        if not m:
            return Decision(False, "unsupported requirement form (URL/VCS/path/marker refused)")
        name = normalize(m.group(1)); pinned_version = m.group(4)
        if not self.T.is_name(name):
            return Decision(False, "name not in trusted index T", name, timings={"index_s": time.perf_counter() - t0})
        t1 = time.perf_counter()
        try:
            meta = _get_json(f"{self.base}/pypi/{name}/json")
        except Exception as e:
            return Decision(False, f"registry lookup failed: {e}", name)
        t2 = time.perf_counter()
        rel = meta.get("releases", {})
        times = [f["upload_time_iso_8601"] for files in rel.values() for f in files]
        if not times:
            return Decision(False, "no files", name)
        now = now or datetime.datetime.now(datetime.timezone.utc)
        first = datetime.datetime.fromisoformat(min(times).replace("Z", "+00:00"))
        if (now - first).days < self.min_age_days or len(rel) < self.min_releases:
            return Decision(False, "provenance policy: too young / too few releases", name)
        version = pinned_version or meta["info"]["version"]
        files = rel.get(version) or []
        wheels = [f for f in files if f["filename"].endswith(".whl") and "none-any" in f["filename"]] or \
                 [f for f in files if f["filename"].endswith(".whl")] or files
        if not wheels:
            return Decision(False, "pinned version has no files", name, version)
        f = wheels[0]
        dec = Decision(True, "ok", name, version, f["filename"], f["digests"]["sha256"])
        t3 = time.perf_counter()
        try:
            prov = _get_json(f"{self.base}/integrity/{name}/{version}/{f['filename']}/provenance",
                             accept="application/vnd.pypi.integrity.v1+json")
            for b in prov.get("attestation_bundles", []):
                for att in b.get("attestations", []):
                    st = json.loads(base64.b64decode(att["envelope"]["statement"]))
                    if any(s.get("digest", {}).get("sha256") == dec.sha256 for s in st.get("subject", [])):
                        dec.attested = True
        except Exception:
            pass
        t4 = time.perf_counter()
        if self.require_attestation and not dec.attested:
            dec.allowed, dec.reason = False, "no PEP 740 attestation bound to the pinned digest"
        dec.timings = {"index_s": t1 - t0, "registry_s": t2 - t1, "policy_s": t3 - t2,
                       "attestation_s": t4 - t3, "total_s": t4 - t0}
        return dec

    @staticmethod
    def pinned_requirement(dec: Decision) -> str:
        return f"{dec.name}=={dec.version} --hash=sha256:{dec.sha256}\n"

    def install(self, requirement, target_dir, download_only=True):
        """Check, then let pip fetch exactly the pinned artifact (hash-checking mode, no deps here:
        dependencies come back through check() as separate 'transitive' requests)."""
        dec = self.check(requirement)
        if not dec.allowed:
            return dec, None
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            fh.write(self.pinned_requirement(dec)); req = fh.name
        cmd = [sys.executable, "-m", "pip", "download" if download_only else "install", "--no-deps",
               "--require-hashes", "-r", req, "-d" if download_only else "--target", target_dir, "-q",
               "--only-binary=:all:", "--index-url", f"{self.base}/simple"]
        t = time.perf_counter(); r = subprocess.run(cmd, capture_output=True, text=True)
        return dec, {"returncode": r.returncode, "seconds": time.perf_counter() - t, "stderr": r.stderr[-300:]}
