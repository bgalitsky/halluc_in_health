% ============================================================================
% revision.pl -- belief revision axioms A1-A5 and the transition R_q (Eq. 9)
%
% revise(+Mode, +C, +A, +O, +T0, +T1, -Outcome, -Cert)
%   Outcome = replace(V) | retain(V) | suspend | unknown | conflict
%           | unresolved(Outcomes)                               (A5)
%   Mode    = full        : the axioms as stated in Section 7.1
%           | no_ca       : ablation -- no counter-abductive search: an
%                           explanation of a cue that is merely *consistent*
%                           with T is promoted to a categorical update
%           | omniscient  : ablation of A1 -- evidence is not scoped by
%                           access, receipt time, or testimony warrant
% ============================================================================

inf_priority(1000000).
testimony_priority(5).

revise(C, A, O, T0, T1, Outcome, Cert) :-
    revise(full, C, A, O, T0, T1, Outcome, Cert).

%   Mode = monotonic : ablation -- a classical monotone reasoner: undercutters
%                      are ignored and a commitment is never withdrawn
%                      (a suspension is reported as retention of the prior)
revise(monotonic, C, A, O, T0, T1, Outcome, Cert) :- !,
    revise(mono_inner, C, A, O, T0, T1, Out0, Cert),
    (   Out0 == suspend, prior_state(C, A, O, T0, prior(V0, _, _))
    ->  Outcome = retain(V0)
    ;   Outcome = Out0
    ).
revise(Mode, C, A, O, T0, T1, Outcome, Cert) :-
    prior_state(C, A, O, T0, Prior),
    (   Prior = unresolved(F)
    ->  Outcome = unresolved([prior(F)]), Cert = cert(a5, prior_unresolved(F))
    ;   window_open_events(Mode, C, A, O, T0, T1, Open),
        findall(Out-Ce,
                (   subseq_of(Open, S),
                    transition(Mode, C, A, O, T0, T1, Prior, S, Out, Ce)
                ),
                Pairs),
        pairs_keys(Pairs, Outs0), sort(Outs0, Outs),
        (   Outs = [Single]
        ->  Outcome = Single, Pairs = [_-Cert|_]
        ;   Outcome = unresolved(Outs),
            Cert = cert(a5, open_access(Open), Pairs)
        )
    ).

% prior(V0, Basis, BasisTime) | none | unresolved(Field)
prior_state(C, A, O, T0, Prior) :-
    belief(C, A, O, T0, R),
    (   R = certified(unknown, _) -> Prior = none
    ;   R = certified(V0, [B|_])
    ->  basis_time(C, B, BT), Prior = prior(V0, B, BT)
    ;   R = unresolved(F, _) -> Prior = unresolved(F)
    ).

basis_time(C, lookback(E), T) :- event(C, E, _, _, _, T).
basis_time(C, prior(W), T)    :- prior(C, _, _, _, T, W).

in_window(Mode, T0, T1, R) :-
    (   Mode == omniscient -> R > T0 ; R > T0, R =< T1 ).

window_open_events(omniscient, _, _, _, _, _, []) :- !.
window_open_events(_, C, A, O, T0, T1, Open) :-
    findall(Tm-E, (event(C, E, _, O, _, Tm), Tm > T0, Tm =< T1,
                   access(C, A, E, open)), Open).

% ---------------------------------------------------------------------------
% A1: evidence available to the agent within (T0, T1]
% ---------------------------------------------------------------------------
window_observation(Mode, C, A, O, T0, T1, S, Obs) :-
    findall(Tm-E,
            (   event(C, E, _, O, _, Tm), Tm > T0, Tm =< T1,
                (   Mode == omniscient -> true
                ;   access(C, A, E, yes) -> true
                ;   memberchk(Tm-E, S)
                )
            ), L),
    (   L == [] -> Obs = none
    ;   msort(L, LS), last(LS, Tm-E), event(C, E, _, O, V, _),
        Obs = obs(E, V, Tm)
    ).

window_cue_literals(Mode, C, A, T0, T1, Lits, CueIds) :-
    findall(Id-Ls,
            (   cue(C, Ag, Id, R, Ls),
                (Mode == omniscient -> true ; Ag == A),
                in_window(Mode, T0, T1, R)
            ), Ps),
    pairs_keys_values(Ps, CueIds, Lss),
    append(Lss, Lits).

window_testimony(Mode, C, A, O, T0, T1, Reports) :-
    findall(report(S, V, EvT, Trust),
            (   testimony(C, S, Ag, O, V, R, EvT),
                (Mode == omniscient -> true ; Ag == A),
                in_window(Mode, T0, T1, R),
                (   Mode == omniscient -> Trust = trusted
                ;   trusted(C, A, S) -> Trust = trusted
                ;   Trust = untrusted
                )
            ), Reports).

window_retractions(mono_inner, _, _, _, _, []) :- !.
window_retractions(Mode, C, A, T0, T1, Ws) :-
    findall(W, (retraction(C, A, W, R), in_window(Mode, T0, T1, R)), Ws).

% ---------------------------------------------------------------------------
% One completion: build T, compute supports (A3), apply Eq. (9) (A4).
% ---------------------------------------------------------------------------
transition(Mode, C, A, O, T0, T1, Prior, S, Out, Cert) :-
    domain(C, O, Vals),
    findall(v(O, X), member(X, Vals), DomAtoms),
    exactly_one(DomAtoms, DomAx),
    findall(F, constraint(C, F), Rules),
    window_observation(Mode, C, A, O, T0, T1, S, Obs),
    window_cue_literals(Mode, C, A, T0, T1, CueLits, CueIds),
    window_testimony(Mode, C, A, O, T0, T1, Reports),
    window_retractions(Mode, C, A, T0, T1, Retr),
    prior_basis_time(Prior, BT),
    % a trusted report about a later event supersedes an earlier observation
    findall(V-EvT, (member(report(_, V, EvT, trusted), Reports), EvT >= BT), TrustedTs),
    (   Obs = obs(_, Vo, To), \+ (member(_-ET, TrustedTs), ET > To)
    ->  ObsLits = [v(O, Vo)]
    ;   ObsLits = [], To = -1
    ),
    findall(V, (member(V-ET, TrustedTs), ET >= To), TestVals),
    append([[DomAx], Rules, CueLits, ObsLits], T),
    (   \+ sat(T)
    ->  Out = conflict, Cert = cert(transition, conflict, theory(T))
    ;   strict_supports(T, O, Vals, SStrict),
        def_supports(Mode, C, T, O, CueLits, TestVals, SDef),
        append(SStrict, SDef, Supports),
        vstar(Supports, VStar),
        u0(C, A, T, O, Prior, Retr, U0),
        apply_eq9(Prior, VStar, U0, Out, Row),
        Cert = cert(transition, row(Row),
                    prior(Prior), evidence(obs(Obs), cues(CueIds), reports(Reports),
                                           retractions(Retr)),
                    supports(Supports), vstar(VStar), u0(U0), theory(T))
    ).

prior_basis_time(prior(_, _, BT), BT) :- !.
prior_basis_time(_, -1).

strict_supports(T, O, Vals, S) :-
    inf_priority(Inf),
    findall(V-Inf, (member(V, Vals), ent(T, v(O, V))), S).

def_supports(Mode, C, T, O, CueLits, TestVals, S) :-
    findall(V-P,
            (   warrant(C, _, Ant, Clr, O, V, P),
                ent(T, and(Ant, Clr)),
                sat([v(O, V)|T])
            ), SW),
    testimony_priority(TP),
    findall(V-TP, (member(V, TestVals), sat([v(O, V)|T])), ST),
    (   Mode == no_ca
    ->  abductive_promotions(C, T, O, CueLits, SA)
    ;   SA = []
    ),
    append([SW, ST, SA], S).

% no-CA ablation: any value whose atom shares a domain rule with an established
% observation (a cue atom, or an effect entailed by T) and is consistent with T
% is accepted as "the explanation" of that observation.
abductive_promotions(C, T, O, CueLits, SA) :-
    atoms_of(CueLits, CueAtoms),
    atoms_of(T, TA),
    findall(X, (member(X, TA), X \= v(_, _), ent(T, X)), Derived),
    append(CueAtoms, Derived, Established0), sort(Established0, Established),
    findall(V-4,
            (   constraint(C, F), atoms_of(F, FA),
                member(v(O, V), FA),
                member(EA, Established), memberchk(EA, FA),
                sat([v(O, V)|T])
            ), SA0),
    sort(SA0, SA).

vstar([], []) :- !.
vstar(Supports, VStar) :-
    pairs_values(Supports, Ps), max_list(Ps, Max),
    findall(V, member(V-Max, Supports), Vs0), sort(Vs0, VStar).

u0(_, _, T, O, prior(V0, B, _), Retr, U0) :- !,
    (   ent(T, not(v(O, V0)))                         -> U0 = defeated(exclusion)
    ;   B = prior(W), memberchk(W, Retr)              -> U0 = defeated(undercut(W))
    ;   U0 = no
    ).
u0(_, _, _, _, _, _, no).

% Eq. (9)
apply_eq9(prior(V0, _, _), VStar, U0, Out, Row) :- !,
    (   VStar = [V], V \== V0     -> Out = replace(V),  Row = 1
    ;   VStar = [V0]              -> Out = retain(V0),  Row = 2
    ;   VStar = [_, _|_]          -> Out = suspend,     Row = 3
    ;   U0 \== no                 -> Out = suspend,     Row = 4
    ;   Out = retain(V0), Row = 5
    ).
apply_eq9(none, VStar, _, Out, Row) :-
    (   VStar = [V]               -> Out = replace(V),  Row = adopt
    ;   VStar = [_, _|_]          -> Out = suspend,     Row = 3
    ;   Out = unknown, Row = no_prior_no_support
    ).

% Theory used for a transition (for countermodels in the verifier).
transition_theory(C, A, O, T0, T1, T) :-
    revise(full, C, A, O, T0, T1, _, Cert),
    (   Cert = cert(transition, _, _, _, _, _, _, theory(T)) -> true
    ;   Cert = cert(transition, conflict, theory(T)) -> true
    ;   Cert = cert(a5, _, [_-cert(transition, _, _, _, _, _, _, theory(T))|_]) -> true
    ;   T = []
    ).
