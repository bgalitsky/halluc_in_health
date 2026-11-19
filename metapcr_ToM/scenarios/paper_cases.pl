% ============================================================================
% paper_cases.pl -- every worked example in the paper, encoded as case records
% ============================================================================

% ---------------------------------------------------------------------------
% Section 5.2: Prakash et al. Fig. 8 -- Max fills an opaque jar, Karen absent
% ---------------------------------------------------------------------------
event(jar_u, e2, max, jar, coffee, 2).
domain(jar_u, jar, [tea, coffee]).

% Hypothetical earlier assignment by Karen (false belief with a valid proof)
event(jar, e1, karen, jar, tea, 1).
event(jar, e2, max,   jar, coffee, 2).
domain(jar, jar, [tea, coffee]).
visible(jar, max, karen, 1).         % Max saw Karen fill the jar ...
perceptible(jar, max, e1).
visible(jar, max, karen, 2).         % ... and could see that she was away at the refill
% Section 8.1.0.1: revision after testimony (received t=4, about the event at t=2)
testimony(jar, max, karen, jar, coffee, 4, 2).
trusted(jar, karen, max).
% Eq. (11) applied-ToM bridge
intends(jar, karen, want_tea).
policy(jar, jar, tea,    want_tea, pour_from_jar).
policy(jar, jar, coffee, want_tea, brew_fresh_tea).

% Same, but the testimony has no warrant
event(jar_nt, e1, karen, jar, tea, 1).
event(jar_nt, e2, max,   jar, coffee, 2).
domain(jar_nt, jar, [tea, coffee]).
testimony(jar_nt, max, karen, jar, coffee, 4, 2).

% Visibility-only counterfactual: Karen observes the refill
event(jar_vis, e1, karen, jar, tea, 1).
event(jar_vis, e2, max,   jar, coffee, 2).
visible(jar_vis, karen, max, 2).
perceptible(jar_vis, karen, e2).

% Access to the refill left open by the source record (A5)
event(jar_open, e1, karen, jar, tea, 1).
event(jar_open, e2, max,   jar, coffee, 2).
access_open(jar_open, karen, e2).

% Open access to an event that re-asserts the same value: completions agree
event(jar_open_same, e1, karen, jar, tea, 1).
event(jar_open_same, e2, max,   jar, tea, 2).
access_open(jar_open_same, karen, e2).

% Nested query without Max's evidence about Karen's absence at t=2
event(jar_nest_open, e1, karen, jar, tea, 1).
event(jar_nest_open, e2, max,   jar, coffee, 2).
visible(jar_nest_open, max, karen, 1).
perceptible(jar_nest_open, max, e1).

% ---------------------------------------------------------------------------
% Section 7.2: MuSeToM valve -- hard negative, matched positive, controls
% ---------------------------------------------------------------------------
valve_case(valve_hn).
valve_case(valve_pos).
valve_case(valve_other).
valve_case(valve_late).
valve_case(valve_retr).
domain(C, water_valve, [closed, open])            :- valve_case(C).
prior(C, carlos, water_valve, closed, 0, w_label) :- valve_case(C).

% hard negative: flooding F with F -> (O \/ X)
cue(valve_hn, carlos, odor_flood, 6, [flood]).
constraint(valve_hn, imp(flood, or(v(water_valve, open), alt_route))).

% matched positive: ReadsOpen(e) /\ BoundTo(e,q) /\ Calibrated(e,tau) -> O
indicator_rule(imp(and(reads_open(ind1), and(bound(ind1, water_valve), calibrated(ind1))),
                   v(water_valve, open))).
constraint(C, R) :- member(C, [valve_pos, valve_other, valve_late]), indicator_rule(R).
cue(valve_pos,   carlos, reading, 6,  [reads_open(ind1), bound(ind1, water_valve), calibrated(ind1)]).
cue(valve_other, maria,  reading, 6,  [reads_open(ind1), bound(ind1, water_valve), calibrated(ind1)]).
cue(valve_late,  carlos, reading, 12, [reads_open(ind1), bound(ind1, water_valve), calibrated(ind1)]).

% authenticated retraction of the sole basis for the prior
retraction(valve_retr, carlos, w_label, 8).

% ---------------------------------------------------------------------------
% Section 4: park leash rule (Table 1)
% ---------------------------------------------------------------------------
leash_case(compliance,     [dog_in_park, on_leash, under_control]).
leash_case(underinclusion, [dog_in_park, on_leash]).
leash_case(overinclusion,  [dog_in_park, under_control]).
leash_case(noncompliance,  [dog_in_park]).
legal_fact(C, F) :- leash_case(C, Fs), member(F, Fs).
legal_rule(C, letter, and(dog_in_park, not(on_leash))) :- leash_case(C, _).
legal_rule(C, spirit, not(under_control))               :- leash_case(C, _).

% ---------------------------------------------------------------------------
% Appendix A: the Anamur fuel case
%   c: oil found in the batch at inspection     p: station sold an oil-mixed grade
%   s: station dispensed the batch with oil     x: oil entered after dispensing
%   f: station responsible                      visitor: customer is a foreign visitor
%   k_m_notp: the mechanic knew no oil-mixed grade was sold
% ---------------------------------------------------------------------------
constraint(anamur, c).
constraint(anamur, visitor).
constraint(anamur, iff(c, or(s, x))).                 % T_fuel (Eq. A.2)
constraint(anamur, imp(s, f)).
constraint(anamur_sample, F) :- constraint(anamur, F).
constraint(anamur_sample, not(x)).                    % verified transfer history

motive_rule(anamur, face_saving,        advise_oil_free, and(k_m_notp, and(visitor, wants_reassure))).
motive_rule(anamur, sincere_error,      advise_oil_free, not(k_m_notp)).
motive_rule(anamur, close_conversation, advise_oil_free, and(k_m_notp, wants_end)).

% ---------------------------------------------------------------------------
% Section 8: versioned decision record (Karen and Max agree on the refill)
% ---------------------------------------------------------------------------
team(agree, jar_rec, [karen, max]).
proposal(agree, jar_rec, v1, world(jar, 2, coffee), verify(full, jar, world(jar, 2, coffee), verified, _)).
proposal(agree, jar_rec, v2, world(jar, 2, coffee), verify(full, jar, world(jar, 2, coffee), verified, _)).
accepts(agree, karen, jar_rec, v1, 5).
accepts(agree, max,   jar_rec, v1, 5).
objection(agree, disputed_timestamp, jar_rec, v1, 6).
resolved(agree, disputed_timestamp, 7).
revised_to(agree, jar_rec, v1, v2, 7).
accepts(agree, karen, jar_rec, v2, 8).
accepts(agree, max,   jar_rec, v2, 9).
withdraws(agree, max, jar_rec, v2, 10).

% a matching-choice team whose shared conclusion has no valid proof
team(agree_bad, r, [karen, max]).
proposal(agree_bad, r, v1, world(jar, 3, tea), verify(full, jar, world(jar, 3, tea), verified, _)).
accepts(agree_bad, karen, r, v1, 5).
accepts(agree_bad, max,   r, v1, 5).
