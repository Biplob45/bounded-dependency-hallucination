------------------------------ MODULE InstallPipeline ------------------------------
(***************************************************************************)
(* Zero-trust provenance enforcement between "LLM suggests" and            *)
(* "package installs" (paper Sec. VII).                                     *)
(*                                                                         *)
(* An adversary may (i) register any name it controls in the public        *)
(* registry, (ii) make the assistant suggest any name (prompt injection),  *)
(* and (iii) serve arbitrary artifacts from an alternate index.  A name    *)
(* enters the trusted set only after surviving AdmitAge ticks undetected;  *)
(* detection revokes it.  Installs travel over several channels; the gate  *)
(* enforces T only on the channels in GateCovers.                          *)
(*                                                                         *)
(* NoBypass: every install went through the gate and the installed name    *)
(* was trusted at the instant of installation.                             *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Names,          \* finite universe of package names
    AttNames,       \* names the adversary can register (subset of Names)
    Trusted0,       \* initially trusted names (registered, aged, provenance-verified)
    Deps,           \* Deps[n] = set of declared dependencies of n
    Channels,       \* e.g. {"agent","reqfile","human","transitive","altindex"}
    GateCovers,     \* channels routed through the trust gate
    AtomicGate,     \* TRUE: check-and-install is one step on a pinned artifact
    AdmitAge,       \* ticks a new name must survive before admission
    MaxAge          \* bound on the age counter (keeps the state space finite)

ASSUME /\ AttNames \subseteq Names /\ Trusted0 \subseteq Names
       /\ Trusted0 \cap AttNames = {}
       /\ GateCovers \subseteq Channels
       /\ AtomicGate \in BOOLEAN

VARIABLES registry, age, trusted, suggested, pending, approved, installed, log

vars == <<registry, age, trusted, suggested, pending, approved, installed, log>>

Rec(n, ch, g, t) == [name |-> n, chan |-> ch, viaGate |-> g, trustedAtInstall |-> t]

TypeOK ==
    /\ registry \subseteq Names /\ trusted \subseteq registry
    /\ age \in [Names -> 0..MaxAge]
    /\ suggested \subseteq Names
    /\ pending \subseteq (Names \X Channels)
    /\ approved \subseteq (Names \X Channels)
    /\ installed \subseteq Names

Init ==
    /\ registry = Trusted0
    /\ age = [n \in Names |-> IF n \in Trusted0 THEN MaxAge ELSE 0]
    /\ trusted = Trusted0
    /\ suggested = {}
    /\ pending = {}
    /\ approved = {}
    /\ installed = {}
    /\ log = {}

(* ---------------- adversary and environment ---------------- *)
Register(n) ==
    /\ n \in AttNames \ registry
    /\ registry' = registry \cup {n}
    /\ age' = [age EXCEPT ![n] = 0]
    /\ UNCHANGED <<trusted, suggested, pending, approved, installed, log>>

Tick ==
    /\ \E n \in registry \ trusted : age[n] < MaxAge
    /\ age' = [n \in Names |-> IF n \in registry \ trusted /\ age[n] < MaxAge
                                THEN age[n] + 1 ELSE age[n]]
    /\ UNCHANGED <<registry, trusted, suggested, pending, approved, installed, log>>

Admit(n) ==                       \* provenance policy: survived AdmitAge undetected
    /\ n \in registry \ trusted
    /\ age[n] >= AdmitAge
    /\ trusted' = trusted \cup {n}
    /\ UNCHANGED <<registry, age, suggested, pending, approved, installed, log>>

Detect(n) ==                      \* takedown / revocation of an adversarial name
    /\ n \in AttNames \cap registry
    /\ registry' = registry \ {n}
    /\ trusted' = trusted \ {n}
    /\ age' = [age EXCEPT ![n] = 0]
    /\ UNCHANGED <<suggested, pending, approved, installed, log>>

(* ---------------- assistant and developer ---------------- *)
Suggest(n) ==                     \* any name, incl. injected or hallucinated ones
    /\ n \notin suggested
    /\ suggested' = suggested \cup {n}
    /\ UNCHANGED <<registry, age, trusted, pending, approved, installed, log>>

Request(n, ch) ==
    /\ ch # "transitive"
    /\ n \in suggested
    /\ <<n, ch>> \notin pending
    /\ pending' = pending \cup {<<n, ch>>}
    /\ UNCHANGED <<registry, age, trusted, suggested, approved, installed, log>>

RequestDeps(m) ==                 \* resolver expands dependencies of an installed package
    /\ m \in installed
    /\ \E d \in Deps[m] : <<d, "transitive">> \notin pending
    /\ pending' = pending \cup {<<d, "transitive">> : d \in Deps[m]}
    /\ UNCHANGED <<registry, age, trusted, suggested, approved, installed, log>>

Available(n, ch) == IF ch = "altindex" THEN TRUE ELSE n \in registry

(* ---------------- gate and installer ---------------- *)
GateInstall(n, ch) ==             \* atomic: check trust and install the pinned artifact
    /\ AtomicGate
    /\ ch \in GateCovers
    /\ <<n, ch>> \in pending
    /\ n \in trusted /\ Available(n, ch)
    /\ installed' = installed \cup {n}
    /\ log' = log \cup {Rec(n, ch, TRUE, TRUE)}
    /\ pending' = pending \ {<<n, ch>>}
    /\ UNCHANGED <<registry, age, trusted, suggested, approved>>

GateApprove(n, ch) ==             \* non-atomic gate: decision now, fetch later
    /\ ~AtomicGate
    /\ ch \in GateCovers
    /\ <<n, ch>> \in pending
    /\ n \in trusted
    /\ approved' = approved \cup {<<n, ch>>}
    /\ pending' = pending \ {<<n, ch>>}
    /\ UNCHANGED <<registry, age, trusted, suggested, installed, log>>

FetchInstall(n, ch) ==            \* time-of-use: trust may have been revoked meanwhile
    /\ <<n, ch>> \in approved
    /\ Available(n, ch)
    /\ installed' = installed \cup {n}
    /\ log' = log \cup {Rec(n, ch, TRUE, n \in trusted)}
    /\ approved' = approved \ {<<n, ch>>}
    /\ UNCHANGED <<registry, age, trusted, suggested, pending>>

DirectInstall(n, ch) ==           \* a channel the gate does not cover
    /\ ch \notin GateCovers
    /\ <<n, ch>> \in pending
    /\ Available(n, ch)
    /\ installed' = installed \cup {n}
    /\ log' = log \cup {Rec(n, ch, FALSE, n \in trusted)}
    /\ pending' = pending \ {<<n, ch>>}
    /\ UNCHANGED <<registry, age, trusted, suggested, approved>>

Next ==
    \/ \E n \in Names : Register(n) \/ Admit(n) \/ Detect(n) \/ Suggest(n) \/ RequestDeps(n)
    \/ Tick
    \/ \E n \in Names, ch \in Channels :
          Request(n, ch) \/ GateInstall(n, ch) \/ GateApprove(n, ch)
          \/ FetchInstall(n, ch) \/ DirectInstall(n, ch)

Spec == Init /\ [][Next]_vars

(* ---------------- properties ---------------- *)
NoBypass == \A r \in log : r.viaGate /\ r.trustedAtInstall

InstalledWereTrusted == \A r \in log : r.trustedAtInstall

\* Sanity (expected to be violated by design): an admitted squat can be installed.
\* It shows that NoBypass is about the pipeline, while squat admission is priced by the game.
NoAdversarialInstall == installed \cap AttNames = {}
==================================================================================
