% ============================================================================
% epistemic.pl -- temporal world-state branch and observer-scoped lookbacks
% (paper Section 5: Eqs. 3-4, Proposition 1, unresolved access, nested beliefs)
% ============================================================================

% ---------------------------------------------------------------------------
% Temporal branch: latest actual assignment up to T, regardless of access.
% ---------------------------------------------------------------------------
world_state(C, O, T, V, E) :-
    findall(Tm-E0, (event(C, E0, _, O, _, Tm), Tm =< T), L),
    L \== [],
    msort(L, S),
    last(S, _-E),
    event(C, E, _, O, V, _).

world_value(C, O, T, V) :-
    (   world_state(C, O, T, V0, _) -> V = V0 ; V = unknown ).

% ---------------------------------------------------------------------------
% Visibility lookback: Access(a, e) in {yes, no, open}.
%   self-action, or Visible(a, b_e, tau_e) /\ EffectPerceptible(a, e) => Access
%   access_open/3 marks a field the source record leaves open (A5).
%   Anything else: absence of access under the encoded observation channels.
% ---------------------------------------------------------------------------
access(C, A, E, yes) :- event(C, E, A, _, _, _), !.
access(C, A, E, yes) :-
    event(C, E, Actor, _, _, T),
    visible(C, A, Actor, T),
    perceptible(C, A, E), !.
access(C, A, E, open) :- access_open(C, A, E), !.
access(_, _, _, no).

% ---------------------------------------------------------------------------
% Binding + answer lookback with admissible completions (Eq. 3, Eq. 4, A5).
%   StatusGoal(E, Status) gives the access status of each event.
%   Only open events later than the latest certain access can change the
%   selected reference, so completions range over those alone.
% ---------------------------------------------------------------------------
lookback_outcomes(C, O, T, StatusGoal, PriorGoal, Outcomes, OpenUsed) :-
    findall(Tm-E, (event(C, E, _, O, _, Tm), Tm =< T, call(StatusGoal, E, yes)), Yes),
    (   Yes == [] -> Floor = -1 ; msort(Yes, YS), last(YS, Floor-_) ),
    findall(Tm-E, (event(C, E, _, O, _, Tm), Tm =< T, Tm > Floor,
                   call(StatusGoal, E, open)), OpenUsed),
    findall(Out,
            (   subseq_of(OpenUsed, S),
                append(Yes, S, Elig),
                select_latest(C, O, Elig, PriorGoal, Out)
            ),
            Outcomes).

select_latest(_, _, [], PriorGoal, Out) :- !,
    (   call(PriorGoal, V, W) -> Out = val(V, prior(W)) ; Out = unknown ).
select_latest(C, O, Elig, _, val(V, lookback(E))) :-
    msort(Elig, S), last(S, _-E),
    event(C, E, _, O, V, _).

subseq_of([], []).
subseq_of([X|Xs], [X|Ys]) :- subseq_of(Xs, Ys).
subseq_of([_|Xs], Ys) :- subseq_of(Xs, Ys).

outcome_value(val(V, _), V).
outcome_value(unknown, unknown).

% belief(+C, +A, +O, +T, -Result)
%   Result = certified(Value, Bases)       (Value may be 'unknown', Prop. 1)
%          | unresolved(open_access(Events), Values)
belief(C, A, O, T, Result) :-
    lookback_outcomes(C, O, T, access(C, A), declared_prior(C, A, O, T), Outs, Open),
    summarize_outcomes(Outs, Open, Result).

declared_prior(C, A, O, T, V, W) :-
    prior(C, A, O, V, Tp, W), Tp =< T, !.

summarize_outcomes(Outs, Open, Result) :-
    maplist(outcome_value, Outs, Vs0),
    sort(Vs0, Vs),
    (   Vs = [V]
    ->  findall(B, member(val(_, B), Outs), Bs0), sort(Bs0, Bs),
        Result = certified(V, Bs)
    ;   pairs_keys(Open, _), findall(E, member(_-E, Open), Es),
        Result = unresolved(open_access(Es), Vs)
    ).

% knowledge requires a certified belief and a separate world-state proof
knows(C, A, O, T, V, Status) :-
    belief(C, A, O, T, R),
    world_value(C, O, T, W),
    (   R = certified(V, _), W == V          -> Status = verified
    ;   R = certified(V, _)                  -> Status = refuted(false_belief(world(W)))
    ;   R = unresolved(F, _)                 -> Status = unresolved(F)
    ;   Status = refuted(no_such_belief)
    ).

% ---------------------------------------------------------------------------
% Nested perspective B_outer B_inner (Section 5.2).  Outer reasons only over
% events Outer accessed; Inner's access is known to Outer when Outer could
% see Inner at the event time (or Inner was the actor); otherwise it is open
% and handled by the same completion rule.
% ---------------------------------------------------------------------------
nested_access(C, Outer, Inner, E, Status) :-
    access(C, Outer, E, yes),
    event(C, E, Actor, _, _, T),
    (   Actor == Inner                 -> Status = yes
    ;   visible(C, Outer, Inner, T)    -> access(C, Inner, E, Status)
    ;   Status = open
    ).
nested_access(C, Outer, _, E, no) :- \+ access(C, Outer, E, yes).

nested_belief(C, Outer, Inner, O, T, Result) :-
    lookback_outcomes(C, O, T, nested_status(C, Outer, Inner),
                      declared_prior(C, Inner, O, T), Outs, Open),
    summarize_outcomes(Outs, Open, Result).

nested_status(C, Outer, Inner, E, S) :- once(nested_access(C, Outer, Inner, E, S)).
