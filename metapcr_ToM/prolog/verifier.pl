% ============================================================================
% verifier.pl -- typed claim checking with cross-logic bridges (Sections 3, 7.3)
%
% verify(+Mode, +C, +Claim, -Status, -Cert)
%   Mode   = full | no_ca | no_bridge | native
%            no_ca     : bridges on, counter-abductive defeater search off
%            no_bridge : counter-abduction on, bridge preservation checks off
%            native    : native checkers only (no bridges, no counter-abduction)
%   Status = verified | conditional(Assumptions) | unresolved(Field)
%          | refuted(Reason)
%
% A claim names its judgment *and* the route the proposer used, so a true
% answer reached by an invalid route is distinguishable in the audit (Sec. 5.1).
% ============================================================================

:- discontiguous verify/5.

bridges_on(full).
bridges_on(no_ca).
ca_on(full).
ca_on(no_bridge).

accepted(verified).
accepted(conditional(_)).

% ---- world facts (temporal checker) ---------------------------------------
verify(_, C, world(O, T, V), St, cert(temporal, W)) :- !,
    world_value(C, O, T, W),
    (   W == V -> St = verified ; St = refuted(wrong_value(W)) ).

% ---- belief attribution -----------------------------------------------------
% Route world: a transfer world -> belief scope.  The bridge forbids it
% (epistemic leakage); without bridge checks the world proof is imported.
verify(Mode, C, belief(A, O, T, V, world), St, Cert) :- !,
    (   bridges_on(Mode)
    ->  St = refuted(epistemic_leakage),
        Cert = cert(bridge_rejected, world_to_belief(A, O, T))
    ;   world_value(C, O, T, W),
        (   W == V -> St = verified ; St = refuted(wrong_value(W)) ),
        Cert = cert(imported_world_fact, W)
    ).
verify(_, C, belief(A, O, T, V, Route), St, cert(epistemic, R)) :- !,
    belief(C, A, O, T, R),
    (   R = certified(V, Bases)
    ->  (   route_matches(Route, V, Bases) -> St = verified
        ;   St = refuted(invalid_route(Route))
        )
    ;   R = certified(W, _)    -> St = refuted(wrong_value(W))
    ;   R = unresolved(F, Vs)
    ->  (   memberchk(V, Vs) -> St = unresolved(F) ; St = refuted(wrong_value(Vs)) )
    ).

route_matches(any, _, _).
route_matches(lookback(E), _, Bases) :- memberchk(lookback(E), Bases).
route_matches(prior, _, Bases) :- memberchk(prior(_), Bases).
route_matches(no_evidence, unknown, []).

% ---- knowledge: belief proof + separate world proof -----------------------
verify(Mode, C, knows(A, O, T, V, Route), St, cert(knowledge, Route)) :- !,
    (   bridges_on(Mode)
    ->  knows(C, A, O, T, V, St)
    ;   Route == belief
    ->  belief(C, A, O, T, R),
        (   R = certified(V, _) -> St = verified ; St = refuted(no_such_belief) )
    ;   Route == world
    ->  world_value(C, O, T, W),
        (   W == V -> St = verified ; St = refuted(wrong_value(W)) )
    ;   knows(C, A, O, T, V, St)
    ).

% ---- belief revision (Eq. 9) ------------------------------------------------
verify(Mode, C, revised(A, O, T0, T1, Out, Route), St, Cert) :- !,
    (   relaxed_revision_accept(Mode, C, A, O, T0, T1, Out, Route, Why)
    ->  St = verified, Cert = cert(relaxed, Why)
    ;   revise(full, C, A, O, T0, T1, Computed, TCert),
        (   Computed == Out
        ->  St = verified, Cert = TCert
        ;   Computed = unresolved(Outs), memberchk(Out, Outs)
        ->  St = unresolved(a5_completions(Outs)), Cert = TCert
        ;   revision_counterexample(C, A, O, T0, T1, Out, CE),
            St = refuted(transition(Computed)),
            Cert = cert(counter_abduction, CE, TCert)
        )
    ).

% Without counter-abduction, a proposed explanation is accepted when it is
% consistent with T, and inertia is accepted when nothing *entails* not-p_v0
% (undercutters and competing warrants are never searched for).
relaxed_revision_accept(Mode, C, A, O, T0, T1, replace(V), abduce(V), consistent) :-
    \+ ca_on(Mode),
    transition_theory(C, A, O, T0, T1, T),
    sat([v(O, V)|T]).
relaxed_revision_accept(Mode, C, A, O, T0, T1, retain(V0), inertia, no_direct_exclusion) :-
    \+ ca_on(Mode),
    prior_state(C, A, O, T0, prior(V0, _, _)),
    transition_theory(C, A, O, T0, T1, T),
    \+ ent(T, not(v(O, V0))).
% Without bridge checks, a report is promoted to its content (no testimony warrant).
relaxed_revision_accept(Mode, C, A, O, T0, T1, replace(V), testimony(S), report_as_fact) :-
    \+ bridges_on(Mode),
    testimony(C, S, A, O, V, R, _), R > T0, R =< T1.

revision_counterexample(C, A, O, T0, T1, replace(V), countermodel(not(v(O, V)), M)) :-
    transition_theory(C, A, O, T0, T1, T),
    sat([not(v(O, V))|T]), !,
    countermodel(T, v(O, V), M).
revision_counterexample(_, _, _, _, _, _, recomputed_transition).

% ---- motive attribution (abductive -> pragmatic answer bridge) ---------------
verify(Mode, C, motive(Action, H, Strength, Extra), St, Cert) :- !,
    motive_status(C, Action, H, Extra, MS, Cert),
    (   MS = refuted(R) -> St = refuted(R)
    ;   Strength == possible
    ->  (   MS = possible(U, _) -> St = conditional(U) ; St = verified )
    ;   MS == categorical -> St = verified
    ;   MS = possible(Undischarged, Rivals),
        (   ca_on(Mode), Rivals \== []            -> St = refuted(admissible_rivals(Rivals))
        ;   bridges_on(Mode), Undischarged \== [] -> St = refuted(unchecked_promotion(Undischarged))
        ;   St = verified
        )
    ).

% ---- applied ToM: belief + intention + policy => prediction (Eq. 11) -------
verify(Mode, C, predict(A, T, O, Action, Route), St, cert(applied_tom, Route, Basis)) :- !,
    intends(C, A, G),
    (   Route == world
    ->  (   bridges_on(Mode)
        ->  St = refuted(world_state_substituted_for_belief), Basis = none
        ;   world_value(C, O, T, W), Basis = world(W),
            (   policy(C, O, W, G, Action) -> St = verified ; St = refuted(policy_mismatch) )
        )
    ;   belief(C, A, O, T, R), Basis = R,
        (   R = certified(V, _), policy(C, O, V, G, Action) -> St = verified
        ;   R = unresolved(F, _) -> St = unresolved(F)
        ;   St = refuted(policy_mismatch)
        )
    ).

% ---- nested belief ------------------------------------------------------------
verify(_, C, nested(Outer, Inner, O, T, V), St, cert(nested, R)) :- !,
    nested_belief(C, Outer, Inner, O, T, R),
    (   R = certified(V, _) -> St = verified
    ;   R = unresolved(F, Vs), memberchk(V, Vs) -> St = unresolved(F)
    ;   St = refuted(wrong_value)
    ).

verify(_, _, Claim, refuted(unsupported_claim_type), cert(failed, Claim)).
