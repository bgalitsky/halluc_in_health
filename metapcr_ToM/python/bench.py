"""Controlled benchmark generator for the MetaPCR mental-state verifier.

Every item is generated from the formal fragment of the paper (finite event
log, total order, single-valued properties, inertia default).  Gold labels are
NOT produced by the Prolog verifier:

* belief items  -> an independent sequential state register (Proposition 1),
                   with admissible completions enumerated for open access (A5);
* revision items -> labels fixed by the item template (the paper's stated
                   outcome for that evidence pattern, Sections 7.1-7.2);
* motive items  -> an independent brute-force propositional checker.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

AGENTS = ["a0", "a1", "a2"]
OBJECTS = ["o0", "o1"]
VALUES = ["v0", "v1", "v2", "v3"]


@dataclass
class Item:
    cid: str
    kind: str                      # belief | revision | motive
    facts: list[str]
    queries: list[dict] = field(default_factory=list)   # each: id, goal, gold, meta
    claims: list[dict] = field(default_factory=list)    # each: id, claim, valid, etype, gold_answer
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Belief tracking (Section 5): random event logs
# ---------------------------------------------------------------------------
def _encode_access(rng, cid, a, e, status):
    """Write facts so that Access(a,e) has the given status. 'no' is encoded in
    several ways (nothing, visibility only, perceptibility only) so the
    conjunctive access rule is exercised."""
    eid, actor, t = e["id"], e["actor"], e["t"]
    if status == "yes":
        return [f"visible({cid},{a},{actor},{t}).", f"perceptible({cid},{a},{eid})."]
    if status == "open":
        return [f"access_open({cid},{a},{eid})."]
    r = rng.random()
    if r < 0.4:
        return []
    if r < 0.7:
        return [f"visible({cid},{a},{actor},{t})."]
    return [f"perceptible({cid},{a},{eid})."]


def register_belief(events, access, priors, a, o, t):
    """Independent reference: sequential observation register (Prop. 1) per
    admissible completion of open access fields (A5)."""
    opens = [e["id"] for e in events
             if e["obj"] == o and e["t"] <= t and access[(a, e["id"])] == "open"]
    outs = set()
    bases = set()
    for k in range(len(opens) + 1):
        for S in itertools.combinations(opens, k):
            reg = priors.get((a, o))
            basis = "prior" if reg is not None else None
            for e in sorted(events, key=lambda e: e["t"]):
                if e["t"] > t:
                    break
                if e["obj"] != o:
                    continue
                st = access[(a, e["id"])]
                if st == "yes" or (st == "open" and e["id"] in S):
                    reg, basis = e["val"], e["id"]
            outs.add(reg if reg is not None else "unknown")
            bases.add(basis)
    if len(outs) == 1:
        return outs.pop(), bases
    return "unresolved", bases


def world_value(events, o, t):
    reg = "unknown"
    wid = None
    for e in sorted(events, key=lambda e: e["t"]):
        if e["t"] <= t and e["obj"] == o:
            reg, wid = e["val"], e["id"]
    return reg, wid


def gen_belief_case(rng, cid, p_open=0.1, p_prior=0.3, p_see=0.5):
    n = rng.randint(2, 6)
    times = sorted(rng.sample(range(1, 20), n))
    events = [dict(id=f"e{k}", actor=rng.choice(AGENTS), obj=rng.choice(OBJECTS),
                   val=rng.choice(VALUES), t=t) for k, t in enumerate(times)]
    access, facts = {}, []
    for e in events:
        facts.append(f"event({cid},{e['id']},{e['actor']},{e['obj']},{e['val']},{e['t']}).")
        for a in AGENTS:
            if a == e["actor"]:
                access[(a, e["id"])] = "yes"
                continue
            r = rng.random()
            st = "open" if r < p_open else ("yes" if r < p_open + (1 - p_open) * p_see else "no")
            access[(a, e["id"])] = st
            facts += _encode_access(rng, cid, a, e, st)
    priors = {}
    for a in AGENTS:
        for o in OBJECTS:
            if rng.random() < p_prior:
                priors[(a, o)] = rng.choice(VALUES)
                facts.append(f"prior({cid},{a},{o},{priors[(a, o)]},0,w_{a}_{o}).")
    # applied-ToM policy (Eq. 11): every agent seeks an object; action depends on believed value
    for a in AGENTS:
        facts.append(f"intends({cid},{a},seek).")
    for o in OBJECTS:
        for v in VALUES:
            facts.append(f"policy({cid},{o},{v},seek,act_{o}_{v}).")
    return events, access, priors, facts


def naive_access(events, access, facts_by_event_visible):
    """Baseline access model: visibility alone suffices and open counts as seen."""
    out = {}
    for (a, eid), st in access.items():
        if st in ("yes", "open"):
            out[(a, eid)] = "yes"
        else:
            out[(a, eid)] = "yes" if (a, eid) in facts_by_event_visible else "no"
    return out


def build_belief_items(rng, n_cases, p_open=0.1):
    items = []
    for i in range(n_cases):
        cid = f"b{i}"
        events, access, priors, facts = gen_belief_case(rng, cid, p_open=p_open)
        vis_only = set()
        for f in facts:
            if f.startswith("visible("):
                _, a, actor, t = f[len("visible("):-2].split(",")
                for e in events:
                    if e["actor"] == actor and str(e["t"]) == t:
                        vis_only.add((a, e["id"]))
        nacc = naive_access(events, access, vis_only)
        it = Item(cid, "belief", facts, meta=dict(events=events))
        tmax = max(e["t"] for e in events)
        qtimes = sorted({tmax, rng.randint(1, tmax)})
        for a in AGENTS:
            for o in OBJECTS:
                for t in qtimes:
                    gold, bases = register_belief(events, access, priors, a, o, t)
                    w, wid = world_value(events, o, t)
                    naive, _ = register_belief(events, nacc, priors, a, o, t)
                    qid = f"{cid}_{a}_{o}_{t}"
                    cat = ("unresolved" if gold == "unresolved" else
                           "unknown" if gold == "unknown" else
                           "true_belief" if gold == w else "false_belief")
                    it.queries.append(dict(id=qid, goal=f"belief({cid},{a},{o},{t})", gold=gold,
                                           cat=cat, world=w,
                                           baselines=dict(omniscient=w, naive_access=naive)))
                    it.queries.append(dict(id=qid + "_w", goal=f"world({cid},{o},{t})", gold=w,
                                           cat="world", world=w, baselines={}))
                    _belief_claims(it, qid, cid, a, o, t, gold, bases, w, wid, access)
        items.append(it)
    return items


def _belief_claims(it, qid, cid, a, o, t, gold, bases, w, wid, access):
    if gold == "unresolved":
        return
    add = it.claims.append
    basis = next(iter(bases)) if len(bases) == 1 else None
    route = ("no_evidence" if gold == "unknown" else
             "prior" if basis == "prior" else f"lookback({basis})" if basis else "any")
    add(dict(id=qid + "_c_ok", claim=f"belief({a},{o},{t},{gold},{route})", valid=True,
             etype="valid_belief", answer_correct=True))
    if w != "unknown" and gold != "unknown" and w != gold:
        add(dict(id=qid + "_c_leak", claim=f"belief({a},{o},{t},{w},world)", valid=False,
                 etype="world_leak_wrong_value", answer_correct=False))
        add(dict(id=qid + "_c_kfb", claim=f"knows({a},{o},{t},{gold},belief)", valid=False,
                 etype="knowledge_from_false_belief", answer_correct=False))
        add(dict(id=qid + "_c_pw", claim=f"predict({a},{t},{o},act_{o}_{w},world)", valid=False,
                 etype="world_substituted_prediction", answer_correct=False))
    if w != "unknown" and w == gold:
        add(dict(id=qid + "_c_k", claim=f"knows({a},{o},{t},{gold},belief_and_world)", valid=True,
                 etype="valid_knowledge", answer_correct=True))
        if access[(a, wid)] == "no":
            # right answer reached through an event the agent could not observe
            add(dict(id=qid + "_c_rr", claim=f"belief({a},{o},{t},{gold},lookback({wid}))",
                     valid=False, etype="true_answer_inaccessible_route", answer_correct=True))
            add(dict(id=qid + "_c_rw", claim=f"belief({a},{o},{t},{gold},world)",
                     valid=False, etype="true_answer_world_route", answer_correct=True))
    if gold != "unknown":
        add(dict(id=qid + "_c_pb", claim=f"predict({a},{t},{o},act_{o}_{gold},belief)", valid=True,
                 etype="valid_prediction", answer_correct=True))


# ---------------------------------------------------------------------------
# 2. Belief revision (Section 7): MuSeToM-style templates with fixed gold
# ---------------------------------------------------------------------------
# template -> (category, gold outcome expressed with v0 / w / x placeholders)
REV_TEMPLATES = {
    "pos_reading":      ("positive",      "replace(w)"),
    "pos_event":        ("positive",      "replace(w)"),
    "pos_testimony":    ("positive",      "replace(w)"),
    "pos_exclusion":    ("positive",      "replace(w)"),      # 2-valued domain only
    "pos_priority":     ("positive",      "replace(w)"),      # 3-valued
    "hn_effect":        ("hard_negative", "retain(v0)"),
    "hn_chain":         ("hard_negative", "retain(v0)"),
    "hn_untrusted":     ("hard_negative", "retain(v0)"),
    "hn_other_agent":   ("hard_negative", "retain(v0)"),
    "hn_late":          ("hard_negative", "retain(v0)"),
    "hn_referent":      ("hard_negative", "retain(v0)"),
    "hn_uncalibrated":  ("hard_negative", "retain(v0)"),
    "hn_unseen_event":  ("hard_negative", "retain(v0)"),
    "en_irrelevant":    ("easy_negative", "retain(v0)"),
    "en_other_object":  ("easy_negative", "retain(v0)"),
    "susp_retraction":  ("suspend",       "suspend"),
    "susp_competing":   ("suspend",       "suspend"),         # 3-valued
    "susp_exclusion3":  ("suspend",       "suspend"),         # 3-valued
    "ret_indep_support": ("retain_after_defeat", "retain(v0)"),
    "unres_open":       ("unresolved",    "unresolved"),
    "ret_open_same":    ("retain_open",   "retain(v0)"),
}
THREE_VALUED = {"pos_priority", "susp_competing", "susp_exclusion3"}
TWO_VALUED_ONLY = {"pos_exclusion"}


def _reading(cid, ag, rec, o_bound, o_val, w, calibrated=True, rid="r1"):
    lits = [f"reads({rid},{o_val},{w})", f"bound({rid},{o_bound})"]
    if calibrated:
        lits.append(f"calibrated({rid})")
    return f"cue({cid},{ag},{rid},{rec},[{','.join(lits)}])."


def _reading_rule(cid, o, w, rid="r1"):
    return (f"constraint({cid},imp(and(reads({rid},{o},{w}),and(bound({rid},{o}),calibrated({rid}))),"
            f"v({o},{w}))).")


def revision_item(sid, tmpl, distractor, swap_reports=False):
    a, b, c, o, o2 = "a0", "a1", "a2", "o0", "o1"
    three = tmpl in THREE_VALUED
    vals = ["v0", "v1", "v2"] if three else ["v0", "v1"]
    v0, w, x = "v0", "v1", "v2"
    cid = f"r{sid}_{tmpl}{'_d' if distractor else ''}{'_s' if swap_reports else ''}"
    F = [f"domain({cid},{o},[{','.join(vals)}]).",
         f"domain({cid},{o2},[v0,v1]).",
         f"prior({cid},{a},{o},{v0},0,wp)."]
    claims = []
    mentions = set()          # surface mentions of non-prior values for queried object
    t_a, t_b = (6, 5) if swap_reports else (5, 6)
    if tmpl == "pos_reading":
        F += [_reading(cid, a, 5, o, o, w), _reading_rule(cid, o, w)]; mentions.add(w)
        claims.append(("replace(w)", "abduce(w)", True, "valid_explanation"))
    elif tmpl == "pos_event":
        F += [f"event({cid},e1,{b},{o},{w},5).", f"visible({cid},{a},{b},5).", f"perceptible({cid},{a},e1)."]
        mentions.add(w)
    elif tmpl == "pos_testimony":
        F += [f"testimony({cid},{b},{a},{o},{w},5,4).", f"trusted({cid},{a},{b})."]; mentions.add(w)
        claims.append(("replace(w)", f"testimony({b})", True, "valid_testimony"))
    elif tmpl == "pos_exclusion":
        F += [f"cue({cid},{a},g1,5,[gauge_low(g1)]).", f"constraint({cid},imp(gauge_low(g1),not(v({o},{v0}))))."]
    elif tmpl == "pos_priority":
        F += [f"cue({cid},{a},s1,{t_a},[sign(s1)]).", f"cue({cid},{a},s2,{t_b},[sign(s2)]).",
              f"warrant({cid},ws1,sign(s1),true,{o},{w},4).", f"warrant({cid},ws2,sign(s2),true,{o},{x},3)."]
        mentions |= {w, x}
    elif tmpl == "hn_effect":
        F += [f"cue({cid},{a},f1,5,[effect(f1)]).",
              f"constraint({cid},imp(effect(f1),or(v({o},{w}),alt(f1))))."]; mentions.add(w)
        claims.append(("replace(w)", "abduce(w)", False, "abductive_promotion"))
        claims.append(("retain(v0)", "inertia", True, "valid_inertia"))
    elif tmpl == "hn_chain":
        F += [f"cue({cid},{a},s1,5,[smell(s1)]).", f"constraint({cid},imp(smell(s1),effect(f1))).",
              f"constraint({cid},imp(effect(f1),or(v({o},{w}),alt(f1))))."]; mentions.add(w)
        claims.append(("replace(w)", "abduce(w)", False, "abductive_promotion"))
    elif tmpl == "hn_untrusted":
        F += [f"testimony({cid},{b},{a},{o},{w},5,4)."]; mentions.add(w)
        claims.append(("replace(w)", f"testimony({b})", False, "testimony_as_fact"))
    elif tmpl == "hn_other_agent":
        F += [_reading(cid, b, 5, o, o, w), _reading_rule(cid, o, w)]; mentions.add(w)
        claims.append(("replace(w)", "abduce(w)", False, "other_agents_evidence"))
    elif tmpl == "hn_late":
        F += [_reading(cid, a, 12, o, o, w), _reading_rule(cid, o, w)]; mentions.add(w)
        claims.append(("replace(w)", "abduce(w)", False, "post_cutoff_evidence"))
    elif tmpl == "hn_referent":
        F += [_reading(cid, a, 5, o2, o, w), _reading_rule(cid, o, w)]; mentions.add(w)
        claims.append(("replace(w)", "abduce(w)", False, "wrong_referent"))
    elif tmpl == "hn_uncalibrated":
        F += [_reading(cid, a, 5, o, o, w, calibrated=False), _reading_rule(cid, o, w)]; mentions.add(w)
        claims.append(("replace(w)", "abduce(w)", False, "unlicensed_reading"))
    elif tmpl == "hn_unseen_event":
        F += [f"event({cid},e1,{b},{o},{w},5)."]; mentions.add(w)
    elif tmpl == "en_irrelevant":
        F += [f"cue({cid},{a},n1,5,[weather(n1)])."]
        claims.append(("retain(v0)", "inertia", True, "valid_inertia"))
    elif tmpl == "en_other_object":
        F += [_reading(cid, a, 5, o2, o2, "v1", rid="r2"), _reading_rule(cid, o2, "v1", rid="r2")]
    elif tmpl == "susp_retraction":
        F += [f"retraction({cid},{a},wp,5)."]
        claims.append(("retain(v0)", "inertia", False, "ignored_undercut"))
    elif tmpl == "susp_competing":
        F += [f"cue({cid},{a},s1,{t_a},[sign(s1)]).", f"cue({cid},{a},s2,{t_b},[sign(s2)]).",
              f"warrant({cid},ws1,sign(s1),true,{o},{w},3).", f"warrant({cid},ws2,sign(s2),true,{o},{x},3)."]
        mentions |= {w, x}
        claims.append(("replace(w)", "abduce(w)", False, "unchecked_rival_warrant"))
        claims.append(("retain(v0)", "inertia", False, "ignored_competing_warrant"))
    elif tmpl == "susp_exclusion3":
        F += [f"cue({cid},{a},g1,5,[gauge_low(g1)]).", f"constraint({cid},imp(gauge_low(g1),not(v({o},{v0}))))."]
    elif tmpl == "ret_indep_support":
        F += [f"retraction({cid},{a},wp,{t_b}).", f"cue({cid},{a},l1,{t_a},[label(l1)]).",
              f"warrant({cid},wl,label(l1),true,{o},{v0},3)."]
    elif tmpl == "unres_open":
        F += [f"event({cid},e1,{b},{o},{w},5).", f"access_open({cid},{a},e1)."]; mentions.add(w)
    elif tmpl == "ret_open_same":
        F += [f"event({cid},e1,{b},{o},{v0},5).", f"access_open({cid},{a},e1)."]
    else:
        raise ValueError(tmpl)
    if distractor:
        dv = x if three else w
        F += [f"cue({cid},{a},d1,6,[noise(d1)]).",
              f"event({cid},ed,{c},{o},{dv},7).",                       # unseen by a
              f"event({cid},ed2,{b},{o2},v1,4).", f"visible({cid},{a},{b},4).",
              f"perceptible({cid},{a},ed2)."]
        mentions.add(dv)
    cat, gold_t = REV_TEMPLATES[tmpl]
    sub = {"v0": v0, "w": w, "x": x}
    gold = gold_t.replace("(w)", f"({w})").replace("(v0)", f"({v0})")
    item = Item(cid, "revision", F, meta=dict(sid=sid, tmpl=tmpl, cat=cat, distractor=distractor,
                                             mentions=sorted(mentions), prior=v0))
    goal_args = f"{cid},{a},{o},1,10"
    item.queries.append(dict(id=cid, goal=goal_args, gold=gold, cat=cat))
    # the canonical valid claim plus template-specific (in)valid claims
    if gold != "unresolved":
        item.claims.append(dict(id=cid + "_c_gold", claim=f"revised({a},{o},1,10,{gold},transition)",
                                valid=True, etype="valid_transition", answer_correct=True))
    for k, (out, route, valid, etype) in enumerate(claims):
        out_s = out.replace("(w)", f"({sub['w']})").replace("(v0)", f"({v0})")
        route_s = route.replace("(w)", f"({sub['w']})")
        item.claims.append(dict(id=f"{cid}_c{k}", claim=f"revised({a},{o},1,10,{out_s},{route_s})",
                                valid=valid, etype=etype, answer_correct=(out_s == gold)))
    return item


def build_revision_items(n_stories, distractor):
    items = []
    for sid in range(n_stories):
        for tmpl in REV_TEMPLATES:
            items.append(revision_item(sid, tmpl, distractor))
    return items


def salience_baseline(item):
    """Surface-cue heuristic emulating the failure pattern reported for direct
    prompting: replace the prior with any other value the evidence mentions for
    the queried object; suspend on an explicit retraction; otherwise retain."""
    m = item.meta
    if m["mentions"]:
        return f"replace({m['mentions'][0]})"
    if any(f.startswith("retraction(") for f in item.facts):
        return "suspend"
    return f"retain({m['prior']})"


# ---------------------------------------------------------------------------
# 3. Motive attribution (Section 7.3, Appendix A): random abductive problems
# ---------------------------------------------------------------------------
def _lit(atom, pos):
    return atom if pos else f"not({atom})"


def _conj(lits):
    if len(lits) == 1:
        return lits[0]
    return f"and({lits[0]},{_conj(lits[1:])})"


def _sat(clauses, atoms):
    """clauses: list of python predicates over an assignment dict."""
    for bits in itertools.product([0, 1], repeat=len(atoms)):
        m = dict(zip(atoms, bits))
        if all(c(m) for c in clauses):
            yield m


def build_motive_items(rng, n):
    items = []
    atoms = [f"k{i}" for i in range(6)]
    for i in range(n):
        cid = f"m{i}"
        facts_l = [(x, rng.random() < 0.6) for x in rng.sample(atoms, rng.randint(1, 3))]
        F = [f"constraint({cid},{_lit(x, p)})." for x, p in facts_l]
        theory = [lambda m, x=x, p=p: m[x] == int(p) for x, p in facts_l]
        hyps = {}
        for h in range(rng.randint(1, 4)):
            ctx = [(x, rng.random() < 0.6) for x in rng.sample(atoms, rng.randint(1, 3))]
            hyps[f"h{h}"] = ctx
            F.append(f"motive_rule({cid},h{h},act,{_conj([_lit(x, p) for x, p in ctx])}).")
        models = list(_sat(theory, atoms))

        def admissible(ctx):
            return any(all(m[x] == int(p) for x, p in ctx) for m in models)

        def entailed(ctx):
            return bool(models) and all(all(m[x] == int(p) for x, p in ctx) for m in models)

        it = Item(cid, "motive", F)
        for h, ctx in hyps.items():
            adm = admissible(ctx)
            rivals = [r for r, rc in hyps.items() if r != h and admissible(rc)]
            categorical_ok = adm and not rivals and entailed(ctx)
            etype_cat = ("valid_categorical_motive" if categorical_ok else
                         "inadmissible_motive" if not adm else
                         "motive_promotion_with_rivals" if rivals else
                         "motive_promotion_undischarged")
            it.claims.append(dict(id=f"{cid}_{h}_cat", claim=f"motive(act,{h},categorical,[])",
                                  valid=categorical_ok, etype=etype_cat, answer_correct=categorical_ok))
            it.claims.append(dict(id=f"{cid}_{h}_pos", claim=f"motive(act,{h},possible,[])",
                                  valid=adm, etype="valid_possible_motive" if adm else "inadmissible_motive",
                                  answer_correct=adm))
        items.append(it)
    return items


# ---------------------------------------------------------------------------
# 4. Minimal pairs (Table 6 analogue)
# ---------------------------------------------------------------------------
REVISION_PAIRS = {
    "receipt_cutoff":   ("pos_reading", "hn_late"),
    "referent_swap":    ("pos_reading", "hn_referent"),
    "cue_sufficiency":  ("pos_reading", "hn_effect"),
    "testimony_warrant": ("pos_testimony", "hn_untrusted"),
    "access_to_reading": ("pos_reading", "hn_other_agent"),
}


def build_visibility_pairs(rng, n):
    """Pairs of belief cases identical except one access fact; gold differs."""
    pairs = []
    k = 0
    while len(pairs) < n and k < 50 * n:
        k += 1
        cid = f"vp{k}"
        events, access, priors, facts = gen_belief_case(rng, cid, p_open=0.0)
        tmax = max(e["t"] for e in events)
        a = rng.choice(AGENTS)
        o = rng.choice(OBJECTS)
        evs = [e for e in events if e["obj"] == o and e["actor"] != a]
        if not evs:
            continue
        e = evs[-1]
        acc2 = dict(access)
        acc2[(a, e["id"])] = "no" if access[(a, e["id"])] == "yes" else "yes"
        g1, _ = register_belief(events, access, priors, a, o, tmax)
        g2, _ = register_belief(events, acc2, priors, a, o, tmax)
        if g1 == g2:
            continue
        cid2 = cid + "f"
        facts2 = [f.replace(f"({cid},", f"({cid2},") for f in facts
                  if not (f.startswith(f"visible({cid},{a},{e['actor']},{e['t']})")
                          or f.startswith(f"perceptible({cid},{a},{e['id']})"))]
        if acc2[(a, e["id"])] == "yes":
            facts2 += [f"visible({cid2},{a},{e['actor']},{e['t']}).", f"perceptible({cid2},{a},{e['id']})."]
        w, _ = world_value(events, o, tmax)
        pairs.append(dict(
            a=dict(cid=cid, facts=facts, goal=f"belief({cid},{a},{o},{tmax})", gold=g1, world=w),
            b=dict(cid=cid2, facts=facts2, goal=f"belief({cid2},{a},{o},{tmax})", gold=g2, world=w)))
    return pairs
