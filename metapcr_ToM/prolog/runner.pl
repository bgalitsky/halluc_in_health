% runner.pl -- batch query runner used by the Python harness.
% Reads q(Id, Query) facts, prints "Id<TAB>Summary" per query.
%   swipl -q prolog/metapcr.pl prolog/runner.pl cases.pl queries.pl

:- dynamic q/2.
:- initialization(main, main).

main :-
    forall(q(Id, G),
           (   catch(answer(G, S), E, (term_to_atom(E, EA), atom_concat('error:', EA, S)))
           ->  format("~w\t~w~n", [Id, S])
           ;   format("~w\tfail~n", [Id])
           )).

answer(belief(C, A, O, T), S) :-
    belief(C, A, O, T, R),
    (   R = certified(V, _) -> S = V ; S = unresolved ).
answer(world(C, O, T), V) :- world_value(C, O, T, V).
answer(nested(C, Outer, Inner, O, T), S) :-
    nested_belief(C, Outer, Inner, O, T, R),
    (   R = certified(V, _) -> S = V ; S = unresolved ).
answer(revise(M, C, A, O, T0, T1), S) :-
    revise(M, C, A, O, T0, T1, Out, _),
    (   Out = unresolved(_) -> S = unresolved ; term_to_atom(Out, S) ).
answer(verify(M, C, Claim), S) :-
    verify(M, C, Claim, St, _),
    (   accepted(St)            -> S = accepted
    ;   St = unresolved(_)      -> S = unresolved
    ;   St = refuted(R), functor(R, F, _), atom_concat('rejected:', F, S)
    ).
