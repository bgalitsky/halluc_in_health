% ============================================================================
% abduction.pl -- abductive explanation, counter-abduction, and conditional
% entailment with undischarged assumptions (Sections 3, 7.3; Appendix A)
% ============================================================================

case_theory(C, Extra, Th) :-
    findall(F, constraint(C, F), Th0),
    append(Extra, Th0, Th).

conjuncts(and(F, G), L) :- !, conjuncts(F, L1), conjuncts(G, L2), append(L1, L2, L).
conjuncts(L, L) :- is_list(L), !.
conjuncts(true, []) :- !.
conjuncts(F, [F]).

% motive_status(+C, +Action, +H, +Extra, -Status, -Cert)
%   Extra: adopted assumptions (e.g. a customer's account taken "on your account")
%   Status = categorical
%          | possible(UndischargedAssumptions, AdmissibleRivals)
%          | refuted(inadmissible(Countermodel-free))
motive_status(C, Action, H, Extra, Status, Cert) :-
    motive_rule(C, H, Action, Ctx),
    case_theory(C, Extra, Th),
    (   \+ sat([Ctx|Th])
    ->  Status = refuted(inadmissible), Cert = cert(abductive, H, inconsistent_with(Th))
    ;   counter_abduce(C, Action, H, Th, Rivals, Defeated),
        conjuncts(Ctx, Cs),
        findall(X, (member(X, Cs), \+ ent(Th, X)), Undischarged),
        (   Rivals == [], Undischarged == []
        ->  Status = categorical
        ;   Status = possible(Undischarged, Rivals)
        ),
        Cert = cert(abductive, H, assumptions(Extra), rivals(Rivals), defeated(Defeated))
    ).

% A rival is independently admissible when its context is consistent with the
% case theory; a defeated rival is recorded with the reason it fails.
counter_abduce(C, Action, H, Th, Rivals, Defeated) :-
    findall(R, (motive_rule(C, R, Action, RC), R \== H, sat([RC|Th])), R0),
    sort(R0, Rivals),
    findall(R-inconsistent, (motive_rule(C, R, Action, RC), R \== H, \+ sat([RC|Th])), D0),
    sort(D0, Defeated).

% entail_status(+C, +Extra, +Goal, -Status)
%   grounded                 : entailed by the case theory alone
%   conditional(Assumptions) : entailed only with the adopted assumptions F[{S}]
%   not_entailed(Witness)    : countermodel to the case theory + assumptions
entail_status(C, Extra, Goal, Status) :-
    case_theory(C, [], Th0),
    append(Extra, Th0, Th),
    (   ent(Th0, Goal)  -> Status = grounded
    ;   ent(Th, Goal)   -> minimal_assumptions(Th0, Extra, Goal, Min),
                           Status = conditional(Min)
    ;   sat(Th)         -> countermodel(Th, Goal, W), Status = not_entailed(W)
    ;   Status = inconsistent
    ).

minimal_assumptions(Th0, Extra, Goal, Min) :-
    findall(N-S, (subseq_of(Extra, S), S \== [], append(S, Th0, T), ent(T, Goal),
                  length(S, N)), L),
    msort(L, [_-Min|_]).
