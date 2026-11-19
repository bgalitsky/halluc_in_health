% ============================================================================
% Worked Theory of Mind Scenarios for MetaPCR Prolog Verifier
% Scenarios covered:
%   1. False Belief & Testimony Revision (The Opaque Jar Vignette)
%   2. Abductive Motive & Counter-Abduction (The Anamur Fuel Case)
%   3. Defeasible Hard-Negative & Retraction (The Flooded Field Valve Case)
% ============================================================================

:- use_module(metapcr_tom).

% ----------------------------------------------------------------------------
% SCENARIO 1: Opaque Jar False Belief & Revision After Testimony
% ----------------------------------------------------------------------------
% t=1: Karen fills the opaque jar with tea (Karen observes her own action).
% t=2: Max replaces the contents with coffee while Karen is away (no access).
% t=3: Query Karen's belief vs. world state (False belief check).
% t=4: Max tells Karen the jar has coffee (Trusted testimony updates belief).

event(e1, karen, jar, tea, 1).
event(e2, max,   jar, coffee, 2).

% Karen does NOT have visibility of Max at t=2.
visible(karen, karen, 1).
perceptible(karen, e1).

% Testimony at t=4
testimony(max, karen, state(jar, coffee), 4).
trusted_source(karen, max).

% ----------------------------------------------------------------------------
% SCENARIO 2: Anamur Fuel Contamination (Abduction & Counter-Abduction)
% ----------------------------------------------------------------------------
% The mechanic advises a foreign customer to ask for "oil-free gasoline"
% even though the station only sells standard 95-octane unleaded.
% Hypotheses:
%   - face_saving: Mechanic knows no oil-mixed grade exists, protects local reputation
%   - sincere_error: Mechanic mistakenly believes the station sells two-stroke mix
%   - close_conversation: Mechanic knows no mix exists, just wants to end the chat

% Grounded facts for the Anamur encounter at t=10
fact(no_oil_mixed_grade_sold).
fact(customer_is_foreign_visitor).

% Candidate explanatory rules: motive_rule(Hypothesis, ContextConditions, Action)
motive_rule(face_saving,
            [fact(no_oil_mixed_grade_sold), fact(customer_is_foreign_visitor)],
            advise_ask_oil_free).

motive_rule(sincere_error,
            [],
            advise_ask_oil_free).

motive_rule(close_conversation,
            [fact(no_oil_mixed_grade_sold)],
            advise_ask_oil_free).

% ----------------------------------------------------------------------------
% SCENARIO 3: Defeasible Belief Revision (Hard Negative vs. Retraction)
% ----------------------------------------------------------------------------
% t=5: Carlos initially believes the water valve is closed.
% t=6: Carlos smells/sees flooding (ambiguous cue; rain could also cause it).
%      Because no accessible valve event occurred, inertia retains 'closed'.
% t=8: Retraction undercuts Carlos's initial reason for believing 'closed',
%      forcing suspension of judgment rather than flipping to 'open'.

prior_belief(carlos, water_valve, closed, 5).
retraction(carlos, water_valve, 8).

% ============================================================================
% Demo Runner: Executes all checks and prints proof-carrying outputs
% ============================================================================

run_demo :-
    writeln('=== 1. FALSE BELIEF & TESTIMONY REVISION (JAR VIGNETTE) ==='),
    world_state(jar, 3, W3),
    format('World state at t=3: ~w~n', [W3]),
    verify_claim(believes(karen, jar, tea, 3), S_karen3, Cert_karen3),
    format('Karen believes tea at t=3: ~w | ~w~n', [S_karen3, Cert_karen3]),
    (   knows(karen, jar, tea, 3)
    ->  writeln('Karen knows tea at t=3: TRUE')
    ;   writeln('Karen knows tea at t=3: FALSE (Blocked by world state mismatch)')
    ),
    revise_belief(karen, jar, 4, Rev_karen4),
    format('Karen belief revision at t=4 after testimony: ~w~n~n', [Rev_karen4]),

    writeln('=== 2. ABDUCTION & COUNTER-ABDUCTION (ANAMUR FUEL CASE) ==='),
    verify_claim(motive(mechanic, advise_ask_oil_free, face_saving, 10), S_mot, Cert_mot),
    format('Motive check (face_saving): ~w~nCertificate: ~w~n~n', [S_mot, Cert_mot]),

    writeln('=== 3. DEFEASIBLE REVISION & SUSPENSION (VALVE CASE) ==='),
    revise_belief(carlos, water_valve, 6, Rev_carlos6),
    format('Carlos at t=6 (ambiguous flood cue): ~w~n', [Rev_carlos6]),
    revise_belief(carlos, water_valve, 8, Rev_carlos8),
    format('Carlos at t=8 (after retraction): ~w~n', [Rev_carlos8]).
