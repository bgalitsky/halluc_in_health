% ============================================================================
% logic.pl -- finite propositional checker used by the MetaPCR native solvers
%
% Formulas:  true | false | Atom | not(F) | and(F,G) | or(F,G) | imp(F,G)
%            | iff(F,G) | [F1,...,Fn]   (a list is read as a conjunction)
% Any other ground term is an atom (e.g. v(jar,tea), reads(r1,valve,open)).
%
% Implements the tests of Axiom A2 (paper Eq. 6):
%     Ent(T, psi)  <=>  SAT(T) and UNSAT(T and not psi)
% and returns witnesses (countermodels) for failed entailments, as used by
% counter-abduction (Eq. 10, Eq. A.2).
% ============================================================================

:- module(logic, [atoms_of/2, sat/1, sat_model/2, ent/2, countermodel/3,
                  true_atoms/2, exactly_one/2]).

:- use_module(library(assoc)).
:- use_module(library(lists)).
:- use_module(library(apply)).

connective(true).
connective(false).

atoms_of(F, Atoms) :-
    phrase(fatoms(F), L0),
    sort(L0, Atoms).

fatoms(V) --> { var(V), !, instantiation_error(V) }.
fatoms(L) --> { is_list(L) }, !, fatoms_list(L).
fatoms(T) --> { atom(T), connective(T) }, !, [].
fatoms(not(F)) --> !, fatoms(F).
fatoms(and(F,G)) --> !, fatoms(F), fatoms(G).
fatoms(or(F,G)) --> !, fatoms(F), fatoms(G).
fatoms(imp(F,G)) --> !, fatoms(F), fatoms(G).
fatoms(iff(F,G)) --> !, fatoms(F), fatoms(G).
fatoms(A) --> [A].

fatoms_list([]) --> [].
fatoms_list([F|Fs]) --> fatoms(F), fatoms_list(Fs).

% ---- three-valued evaluation over a partial assignment (1, 0, u) ----------
v3(L, M, V) :- is_list(L), !, v3_conj(L, M, V).
v3(true, _, 1) :- !.
v3(false, _, 0) :- !.
v3(not(F), M, V) :- !, v3(F, M, V0), neg3(V0, V).
v3(and(F,G), M, V) :- !,
    v3(F, M, A),
    (   A == 0 -> V = 0 ; v3(G, M, B), and3(A, B, V) ).
v3(or(F,G), M, V) :- !,
    v3(F, M, A),
    (   A == 1 -> V = 1 ; v3(G, M, B), or3(A, B, V) ).
v3(imp(F,G), M, V) :- !, v3(or(not(F), G), M, V).
v3(iff(F,G), M, V) :- !,
    v3(F, M, A), v3(G, M, B), iff3(A, B, V).
v3(A, M, V) :- ( get_assoc(A, M, V0) -> V = V0 ; V = u ).

v3_conj([], _, 1).
v3_conj([F|Fs], M, V) :-
    v3(F, M, A),
    (   A == 0 -> V = 0 ; v3_conj(Fs, M, B), and3(A, B, V) ).

neg3(1,0). neg3(0,1). neg3(u,u).
and3(0,_,0) :- !.
and3(_,0,0) :- !.
and3(1,1,1) :- !.
and3(_,_,u).
or3(1,_,1) :- !.
or3(_,1,1) :- !.
or3(0,0,0) :- !.
or3(_,_,u).
iff3(u,_,u) :- !.
iff3(_,u,u) :- !.
iff3(A,A,1) :- !.
iff3(_,_,0).

% ---- model search with pruning on partial assignments -------------------
sat_model(Th, Model) :-
    atoms_of(Th, As),
    empty_assoc(M0),
    search(As, Th, M0, M),
    assoc_to_list(M, Model).

search(As, Th, M0, M) :-
    v3(Th, M0, V),
    V \== 0,
    (   As == []
    ->  V == 1, M = M0
    ;   As = [A|Rest],
        member(B, [1, 0]),
        put_assoc(A, M0, B, M1),
        search(Rest, Th, M1, M)
    ).

sat(Th) :- once(sat_model(Th, _)).

ent(Th, G) :-
    sat(Th),
    \+ sat([not(G)|Th]).

% countermodel(+Theory, +Goal, -TrueAtoms): a model of Theory where Goal fails
countermodel(Th, G, TrueAtoms) :-
    once(sat_model([not(G)|Th], M)),
    true_atoms(M, TrueAtoms).

true_atoms(M, Ts) :- findall(A, member(A-1, M), Ts).

% exactly_one(+Atoms, -Formula): domain axiom "exactly one value holds"
exactly_one([], false).
exactly_one(As, and(AtLeast, AtMost)) :-
    As \== [],
    disj(As, AtLeast),
    findall(not(and(X, Y)), (append(_, [X|Rest], As), member(Y, Rest)), Pairs),
    AtMost = Pairs.

disj([A], A) :- !.
disj([A|As], or(A, D)) :- disj(As, D).
