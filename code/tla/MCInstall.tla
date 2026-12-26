---------------------------- MODULE MCInstall ----------------------------
EXTENDS InstallPipeline
MCNames == {"good", "lib", "squat", "typo"}
MCDeps == [n \in MCNames |-> IF n = "good" THEN {"lib"}
                             ELSE IF n = "lib" THEN {"typo"} ELSE {}]
\* Observer view for TLC: no action reads `log`, and the invariants read only
\* whether every record was via the gate and trusted at install, so states that
\* agree on these two flags are equivalent for checking (same abstraction as modelcheck.py).
MCView == <<registry, age, trusted, suggested, pending, approved, installed,
            \A r \in log : r.viaGate, \A r \in log : r.trustedAtInstall>>
==========================================================================
