% ============================================================================
% legal_agreement.pl -- letter/purpose branches with Decision-Agreement-Approach
% coordinates (Section 4, Eq. 2) and verified agreement over versioned
% decision records (Section 8, Eq. 12)
% ============================================================================

% ---- Section 4 -------------------------------------------------------------
branch_verdict(C, Branch, Verdict) :-
    legal_rule(C, Branch, ViolF),
    findall(F, legal_fact(C, F), Facts0),
    findall(not(A), (atoms_of(ViolF, As), member(A, As), \+ legal_fact(C, A)), Neg),
    append(Facts0, Neg, Facts),            % closed-world grounding of case facts
    (   ent(Facts, ViolF)       -> Verdict = 1
    ;   ent(Facts, not(ViolF))  -> Verdict = 0
    ;   Verdict = open
    ).

% Eq. (2): (D, A, P) = ((1-P)L + P S, 1 - |L - S|, P)
coordinates(C, P, coords(D, Ag, P)) :-
    branch_verdict(C, letter, L),
    branch_verdict(C, spirit, S),
    (   (L == open ; S == open)
    ->  Ag = undetermined,
        (   P =:= 0 -> D = L ; D = S )
    ;   D is (1 - P) * L + P * S,
        Ag is 1 - abs(L - S)
    ).

% Changing the approach maps (D, A, P) |-> (D xor (1-A), A, 1-P)
approach_flip_holds(C) :-
    coordinates(C, 0, coords(D0, A, 0)),
    coordinates(C, 1, coords(D1, A, 1)),
    integer(A),
    D1 =:= D0 xor (1 - A).

% A generated claim of an explicit exemption needs its own source.
check_exemption_claim(C, Kind, Status) :-
    (   rule_source(C, exemption(Kind)) -> Status = verified
    ;   Status = refuted(missing_source(exemption(Kind)))
    ).

% ---- Section 8 -------------------------------------------------------------
current_version(C, R, T, V) :-
    proposal(C, R, V0, _, _),
    \+ revised_to(C, R, _, V0, _),          % V0 is the initial version
    follow_versions(C, R, V0, T, V).

follow_versions(C, R, V, T, Out) :-
    (   revised_to(C, R, V, V1, Tr), Tr =< T
    ->  follow_versions(C, R, V1, T, Out)
    ;   Out = V
    ).

active_accept(C, Agent, R, V, T) :-
    accepts(C, Agent, R, V, Ta), Ta =< T,
    \+ (withdraws(C, Agent, R, V, Tw), Tw >= Ta, Tw =< T).

objections_resolved(C, R, V, T, Open) :-
    findall(O, (objection(C, O, R, V, Tr), Tr =< T,
                \+ (resolved(C, O, Ts), Ts =< T)), Open).

% Eq. (12)
verified_agreement(C, R, T, Status) :-
    current_version(C, R, T, V),
    proposal(C, R, V, Q, ProofGoal),
    team(C, R, Agents),
    (   catch(call(ProofGoal), _, fail) -> Valid = true ; Valid = false ),
    objections_resolved(C, R, V, T, Open),
    findall(Ag, (member(Ag, Agents), \+ active_accept(C, Ag, R, V, T)), Pending),
    (   Valid == false   -> Status = open(invalid_proof(Q))
    ;   Open \== []      -> Status = open(unresolved_objections(Open))
    ;   Pending \== []   -> Status = pending(Pending, version(V))
    ;   Status = verified_agreement(version(V), Q)
    ).

% Behavioural "matching choices" (Simhi et al.): every agent has said yes to
% *some* version of the record -- ignores which version.
matching_choices(C, R, T) :-
    team(C, R, Agents),
    forall(member(Ag, Agents), (accepts(C, Ag, R, _, Ta), Ta =< T)).
