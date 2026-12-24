/* ============================================================================
   ValidLLP4LLM+ Labeled Logic Program (SWI-Prolog)
   Case Study: Validating the HSE 2027 Conference Scope Hallucination
   ----------------------------------------------------------------------------
   Follows the interpreter architecture in Appendix A (`llp_labeled_lp.pl`) of:
   "Validating Clinical Reasoning of LLMs Across Domains with Labeled Logic Programs"
   and the formalization in `HSE_Case_Study.tex`.

   Label format:
     lab(Time, Space, World, Src, Arg, Prob, Res)
     - Time  : time(FromDay, ToDay) relative to index date (2026-12-22 = day 0;
               2027-01-01 = day 10)
     - Space : space(Scope) encoding degree/route scope (e.g., cand_r1, dsc, univ)
     - World : w(actual) vs w(hyp_google) (separates observed KB from LLM assumptions)
     - Src   : src(DocumentId, Reliability)
     - Arg   : arg(Role, Priority, SupportSet, AttackSet)
               Role in {support, attack, exception, neutral}
     - Prob  : prob(Low, High)
     - Res   : res(Count)
   ============================================================================ */

:- use_module(library(lists)).

:- dynamic current_profile/1.
:- dynamic fact/2.
:- dynamic rule/3.

% ----------------------------------------------------------------------------
% 1. Profiles (Section 2 & Appendix A)
% ----------------------------------------------------------------------------
profile(temp,   prof{use_time:true,  use_world:false, use_arg:false, use_prob:false}).
profile(modal,  prof{use_time:false, use_world:true,  use_arg:false, use_prob:false}).
profile(arg,    prof{use_time:false, use_world:false, use_arg:true,  use_prob:false}).
profile(prob,   prof{use_time:false, use_world:false, use_arg:false, use_prob:true }).
profile(hybrid, prof{use_time:true,  use_world:true,  use_arg:true,  use_prob:true }).

set_profile(P) :-
    retractall(current_profile(_)),
    assertz(current_profile(P)).

% ----------------------------------------------------------------------------
% 2. Core Labeled Logic Interpreter (Appendix A with running interval guard)
% ----------------------------------------------------------------------------
prove(ProfileName, Atom, LabelOut) :-
    profile(ProfileName, Prof),
    prove_(Prof, Atom, [], LabelOut).

prove_(Prof, Atom, Seen, Out) :-
    \+ memberchk(Atom, Seen),
    candidate(Prof, Atom, [Atom|Seen], positive, Candidate),
    ( Prof.use_arg == true
    -> \+ blocked(Prof, Atom, [Atom|Seen], Candidate)
    ;  true
    ),
    Out = Candidate.

kind(positive, lab(_,_,_,_,arg(neutral,_,_,_),_,_)).
kind(positive, lab(_,_,_,_,arg(support,_,_,_),_,_)).
kind(opposing, lab(_,_,_,_,arg(Role,_,_,_),_,_)) :- opposing_role(Role).
opposing_role(attack).
opposing_role(exception).

candidate(Prof, Atom, _, Kind, Label) :-
    fact(L, Atom),
    kind(Kind, L),
    apply_profile(Prof, L, Label).
candidate(Prof, Atom, Path, Kind, Label) :-
    rule(L, Atom, Body),
    kind(Kind, L),
    prove_body(Prof, Body, Path, Labels),
    combine_labels(Prof, L, Labels, Merged),
    apply_profile(Prof, Merged, Label).

blocked(Prof, Atom, Path, Support) :-
    Support = lab(T,S,W,_,arg(_,P,_,_),_,_),
    candidate(Prof, Atom, Path, opposing, Rival),
    Rival = lab(U,V,Z,_,arg(_,Q,_,_),_,_),
    Q >= 1, Q >= P,
    space_combine(S, V, _),
    world_combine(W, Z, _),
    time_combine(T, U, _).

prove_body(_, [], _, []).
prove_body(Prof, [pos(A)|Rest], Path, [L|Ls]) :-
    prove_(Prof, A, Path, L),
    prove_body(Prof, Rest, Path, Ls).
prove_body(Prof, [naf(A)|Rest], Path, [L|Ls]) :-
    ground(A),
    \+ prove_(Prof, A, Path, _),
    label_for_naf(Prof, A, L),
    prove_body(Prof, Rest, Path, Ls).
prove_body(Prof, [guard(Goal)|Rest], Path, [L|Ls]) :-
    call(Goal),
    L = lab(none, none, none, src(arithmetic_guard,1.0),
            arg(neutral,0,[],[]), prob(1.0,1.0), none),
    prove_body(Prof, Rest, Path, Ls).

label_for_naf(_, _, lab(none,none,none,src(naf,0.6),
                        arg(neutral,0,[],[]),prob(0.4,0.6),none)).

combine_labels(_, Acc, [], Acc).
combine_labels(Prof, Acc, [L|Ls], Out) :-
    combine2(Prof, L, Acc, Next),
    combine_labels(Prof, Next, Ls, Out).

combine2(Prof, Lp, Acc, Out) :-
    Acc = lab(Ta,Sa,Wa,SrcA,ArgA,ProbA,ResA),
    Lp  = lab(Tp,Sp,Wp,SrcP,ArgP,ProbP,ResP),
    ( Prof.use_time == true  -> time_combine(Ta, Tp, Tout)   ; Tout = Ta ),
    space_combine(Sa, Sp, Sout),
    ( Prof.use_world == true -> world_combine(Wa, Wp, Wout)  ; Wout = Wa ),
    src_combine(SrcA, SrcP, SrcOut),
    arg_combine(ArgA, ArgP, ArgOut),
    ( Prof.use_prob == true  -> prob_combine(ProbA, ProbP, ProbOut) ; ProbOut = ProbA ),
    res_combine(ResA, ResP, ResOut),
    Out = lab(Tout, Sout, Wout, SrcOut, ArgOut, ProbOut, ResOut).

% Running intersection check: rejects empty interval immediately (Section 2.1)
time_combine(none, X, X) :- !.
time_combine(X, none, X) :- !.
time_combine(time(F1,T1), time(F2,T2), time(F,T)) :-
    F is max(F1, F2),
    T is min(T1, T2),
    F =< T.

% Space enforces sort/scope isolation (e.g., cand_r2 cannot merge with dsc)
space_combine(none, X, X) :- !.
space_combine(X, none, X) :- !.
space_combine(space(A), space(A), space(A)).

% World enforces epistemic isolation (actual KB vs unverified LLM assumptions)
world_combine(none, X, X) :- !.
world_combine(X, none, X) :- !.
world_combine(w(A), w(A), w(A)).

src_combine(none, X, X) :- !.
src_combine(X, none, X) :- !.
src_combine(src(Id1,R1), src(Id2,R2), src(ids([Id1,Id2]), R)) :-
    R is R1 * R2.

arg_combine(arg(Role1,P1,S1,A1), arg(Role2,P2,S2,A2), arg(Role,P,S,A)) :-
    role_merge(Role1, Role2, Role),
    P is max(P1, P2),
    append(S1, S2, S0), sort(S0, S),
    append(A1, A2, A0), sort(A0, A).

role_merge(exception, _, exception) :- !.
role_merge(_, exception, exception) :- !.
role_merge(attack, _, attack) :- !.
role_merge(_, attack, attack) :- !.
role_merge(support, support, support) :- !.
role_merge(R1, R2, R) :- (R1 \= neutral -> R = R1 ; R = R2).

prob_combine(prob(L1,H1), prob(L2,H2), prob(L,H)) :-
    L is max(L1, L2),
    H is min(H1, H2),
    L =< H.

res_combine(none, X, X) :- !.
res_combine(X, none, X) :- !.
res_combine(res(A), res(B), res(C)) :- C is A + B.

apply_profile(Prof, lab(T,S,W,Src,Arg,Prob,Res), lab(T2,S2,W2,Src,Arg,Prob2,Res2)) :-
    (Prof.use_time  == true -> T2 = T ; T2 = none),
    S2 = S,
    (Prof.use_world == true -> W2 = W ; W2 = none),
    (Prof.use_prob  == true -> Prob2 = Prob ; Prob2 = prob(1.0,1.0)),
    Res2 = Res.

% ----------------------------------------------------------------------------
% 3. Knowledge Base: Governing HSE Rules vs. Hallucinated Claims
%    Timeline: Day 0 = 2026-12-22 (accessed date), Day 10 = 2027-01-01 (effective)
% ----------------------------------------------------------------------------
load_hse_kb :-
    retractall(fact(_,_)),
    retractall(rule(_,_,_)),

    % --- A. Governing Rules (June 24, 2026 Resolution, Minutes No. 10) ---
    % Note how `space(...)` isolates each degree and route!

    % L_C1: Candidate Route 1 (b >= 2, 0 talks required)
    assertz(rule(
        lab(time(10, 9999), space(cand_r1), w(actual),
            src(hseRules_2026_06_24, 1.0),
            arg(support, 2, [r_c1], []), prob(1.0, 1.0), res(1)),
        meets_pub_threshold(Applicant, candidate),
        [ pos(dossier(Applicant, _N, _A, _U, B, _C, _T, _P)),
          guard(B >= 2) ]
    )),

    % L_C2: Candidate Route 2 (b >= 1, c >= 1, t >= 1) -- Jan 1, 2027 talk rule
    assertz(rule(
        lab(time(10, 9999), space(cand_r2), w(actual),
            src(hseRules_2026_06_24, 1.0),
            arg(support, 2, [r_c2, hseNotice_2027], []), prob(1.0, 1.0), res(1)),
        meets_pub_threshold(Applicant, candidate),
        [ pos(dossier(Applicant, _N, _A, _U, B, C, T, _P)),
          guard((B >= 1, C >= 1, T >= 1)) ]
    )),

    % L_C3: Candidate Route 3 (n >= 2, t >= 2) -- Jan 1, 2027 talk rule
    assertz(rule(
        lab(time(10, 9999), space(cand_r3), w(actual),
            src(hseRules_2026_06_24, 1.0),
            arg(support, 2, [r_c3, hseNotice_2027], []), prob(1.0, 1.0), res(1)),
        meets_pub_threshold(Applicant, candidate),
        [ pos(dossier(Applicant, N, _A, _U, _B, _C, T, _P)),
          guard((N >= 2, T >= 2)) ]
    )),

    % L_D: Doctor of Sciences (DSc) Route (n >= 10, a >= 5, u >= 2; NO talk/paper req)
    assertz(rule(
        lab(time(10, 9999), space(dsc), w(actual),
            src(hseRules_2026_06_24, 1.0),
            arg(support, 2, [r_dsc], []), prob(1.0, 1.0), res(1)),
        meets_pub_threshold(Applicant, dsc),
        [ pos(dossier(Applicant, N, A, U, _B, _C, _T, _P)),
          guard((N >= 10, A >= 5, U >= 2)) ]
    )),

    % --- B. Google AI Overview Hallucinated Rules (Isolated in w(hyp_google)) ---
    % H_T: Every DSc applicant must give >= 1 qualifying main-program talk
    assertz(rule(
        lab(time(10, 9999), space(dsc), w(hyp_google),
            src(google_ai_overview, 0.5),
            arg(support, 1, [h_T], []), prob(0.5, 0.8), res(1)),
        hallucinated_claim_HT(Applicant),
        [ pos(meets_pub_threshold(Applicant, dsc)),
          pos(dossier(Applicant, _N, _A, _U, _B, _C, T, _P)),
          guard(T >= 1) ]
    )),

    % H_P: Every DSc applicant must publish >= 1 qualifying conference paper
    assertz(rule(
        lab(time(10, 9999), space(dsc), w(hyp_google),
            src(google_ai_overview, 0.5),
            arg(support, 1, [h_P], []), prob(0.5, 0.8), res(1)),
        hallucinated_claim_HP(Applicant),
        [ pos(meets_pub_threshold(Applicant, dsc)),
          pos(dossier(Applicant, _N, _A, _U, _B, _C, _T, P)),
          guard(P >= 1) ]
    )),

    % --- C. Defeasible Exceptions / Counterexample Attacks ---
    % When a DSc dossier satisfies R_D with T = 0, it directly defeats H_T
    assertz(rule(
        lab(time(10, 9999), space(dsc), w(actual),
            src(counterexample_witness, 1.0),
            arg(exception, 3, [], [witness_no_talk]), prob(1.0, 1.0), res(1)),
        hallucinated_claim_HT(Applicant),
        [ pos(meets_pub_threshold(Applicant, dsc)),
          pos(dossier(Applicant, _N, _A, _U, _B, _C, 0, _P)) ]
    )),

    % When a DSc dossier satisfies R_D with P = 0, it directly defeats H_P
    assertz(rule(
        lab(time(10, 9999), space(dsc), w(actual),
            src(counterexample_witness, 1.0),
            arg(exception, 3, [], [witness_no_paper]), prob(1.0, 1.0), res(1)),
        hallucinated_claim_HP(Applicant),
        [ pos(meets_pub_threshold(Applicant, dsc)),
          pos(dossier(Applicant, _N, _A, _U, _B, _C, _T, 0)) ]
    )),

    % --- D. Test Dossiers (Facts) ---
    % 1. Witness Dossier (Step 7): (n,a,u,b,c,t,p) = (10, 5, 2, 10, 0, 0, 0)
    %    Valid at defense date >= Jan 1, 2027 (time(10, 9999)), scope dsc, actual world
    assertz(fact(
        lab(time(10, 9999), space(dsc), w(actual),
            src(applicant_dossier, 1.0),
            arg(support, 2, [witness_dsc], []), prob(1.0, 1.0), res(1)),
        dossier(witness_dsc, 10, 5, 2, 10, 0, 0, 0)
    )),

    % 2. Control Candidate Dossier WITHOUT talk (Step 8 Control): (n,a,u,b,c,t,p) = (2, 0, 0, 1, 1, 0, 0)
    assertz(fact(
        lab(time(10, 9999), space(cand_r2), w(actual),
            src(control_dossier_no_talk, 1.0),
            arg(support, 2, [ctrl_no_talk], []), prob(1.0, 1.0), res(1)),
        dossier(ctrl_cand_t0, 2, 0, 0, 1, 1, 0, 0)
    )),

    % 3. Control Candidate Dossier WITH 1 talk (Step 8 Control): (n,a,u,b,c,t,p) = (2, 0, 0, 1, 1, 1, 0)
    assertz(fact(
        lab(time(10, 9999), space(cand_r2), w(actual),
            src(control_dossier_with_talk, 1.0),
            arg(support, 2, [ctrl_with_talk], []), prob(1.0, 1.0), res(1)),
        dossier(ctrl_cand_t1, 2, 0, 0, 1, 1, 1, 0)
    )),

    % 4. Temporal Boundary Test: DSc dossier evaluated BEFORE Jan 1, 2027 (day 0 = Dec 22, 2026)
    assertz(fact(
        lab(time(0, 5), space(dsc), w(actual),
            src(early_dossier, 1.0),
            arg(support, 2, [early_dsc], []), prob(1.0, 1.0), res(1)),
        dossier(early_dsc_2026, 10, 5, 2, 10, 0, 0, 0)
    )).

% ----------------------------------------------------------------------------
% 4. Abductive Diagnosis (Section 3.3): What missing premise would validate H_T / H_P?
% ----------------------------------------------------------------------------
abduce_missing_premises(Claim, MissingAxioms) :-
    ( Claim == h_T ->
        MissingAxioms = [
            missing_axiom(scope_bridge,
                "Extend Candidate Route 2 talk minimum (t >= 1) to all DSc dossiers")
        ]
    ; Claim == h_P ->
        MissingAxioms = [
            missing_axiom(scope_bridge,
                "Extend Candidate Route 2 talk minimum (t >= 1) to all DSc dossiers"),
            missing_axiom(activity_equivalence,
                "Equate every qualifying main-program talk with a proceedings paper (t >= 1 => p >= 1)")
        ]
    ).

% ----------------------------------------------------------------------------
% 5. Validation Runner & Demonstration
% ----------------------------------------------------------------------------
run_validation :-
    load_hse_kb,
    writeln('=== ValidLLP4LLM+ Verification Trace: HSE 2027 Scope Hallucination ==='), nl,

    % Check 1: Does witness_dsc meet governing DSc publication thresholds in w(actual)?
    ( once(prove(hybrid, meets_pub_threshold(witness_dsc, dsc), L_dsc))
    -> format('[PASS] Witness dossier satisfies DSc rules in w(actual): ~w~n', [L_dsc])
    ;  writeln('[FAIL] Witness dossier rejected.')
    ),

    % Check 2: Are Google hallucinated claims H_T and H_P derivable in w(actual)?
    ( once(prove(hybrid, hallucinated_claim_HT(witness_dsc), _))
    -> writeln('[UNEXPECTED] H_T proved.')
    ;  writeln('[DEFEATED] Hallucinated claim H_T (mandatory talk) fails in w(actual) & is blocked by witness (t=0).')
    ),
    ( once(prove(hybrid, hallucinated_claim_HP(witness_dsc), _))
    -> writeln('[UNEXPECTED] H_P proved.')
    ;  writeln('[DEFEATED] Hallucinated claim H_P (mandatory paper) fails in w(actual) & is blocked by witness (p=0).')
    ), nl,

    % Check 3: Paired Control for Candidate Route 2 (preserving genuine obligations)
    writeln('--- Control Check: Candidate Route 2 (1 List B + 1 List C article) ---'),
    ( once(prove(hybrid, meets_pub_threshold(ctrl_cand_t0, candidate), _))
    -> writeln('[FAIL] Candidate with t=0 should NOT pass.')
    ;  writeln('[PASS] Candidate with t=0 correctly rejected (genuine obligation preserved).')
    ),
    ( once(prove(hybrid, meets_pub_threshold(ctrl_cand_t1, candidate), L_c2))
    -> format('[PASS] Candidate with t=1 satisfies Route 2: ~w~n', [L_c2])
    ;  writeln('[FAIL] Candidate with t=1 should pass.')
    ), nl,

    % Check 4: Temporal Guard Check (Dec 22, 2026 vs Jan 1, 2027 rules)
    writeln('--- Temporal Guard Check: Dossier evaluated in Dec 2026 [0,5] against Jan 2027 rules [10,9999] ---'),
    ( once(prove(hybrid, meets_pub_threshold(early_dsc_2026, dsc), _))
    -> writeln('[FAIL] Temporal guard leaked.')
    ;  writeln('[PASS] Empty time intersection [0,5] ^ [10,9999] = empty blocks post-2027 rule application in 2026.')
    ), nl,

    % Check 5: Abductive explanation of missing premises
    writeln('--- Abductive Diagnosis (Section 3.3) ---'),
    abduce_missing_premises(h_T, DeltaT),
    abduce_missing_premises(h_P, DeltaP),
    format('Missing premises required for H_T: ~w~n', [DeltaT]),
    format('Missing premises required for H_P: ~w~n', [DeltaP]).

:- initialization(run_validation, main).
