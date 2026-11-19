% Unit tests: each worked example in the paper, with the outcome the text states.
% Run:  swipl -q -g "run_tests,halt" prolog/metapcr.pl scenarios/paper_cases.pl tests/test_paper.pl

:- use_module(library(plunit)).


:- begin_tests(sec5_lookbacks).
test(world_branch_coffee)            :- world_value(jar, jar, 3, coffee).
test(fig8_karen_unknown)             :- belief(jar_u, karen, jar, 3, certified(unknown, [])).
test(false_belief_tea_valid_proof)   :- belief(jar, karen, jar, 3, certified(tea, [lookback(e1)])).
test(knowledge_blocked)              :- knows(jar, karen, jar, 3, tea, refuted(false_belief(world(coffee)))).
test(visibility_flip_changes_belief) :- belief(jar_vis, karen, jar, 3, certified(coffee, [lookback(e2)])).
test(visibility_flip_keeps_world)    :- world_value(jar, jar, 3, W), world_value(jar_vis, jar, 3, W).
test(a5_conflicting_completions)     :- belief(jar_open, karen, jar, 3, unresolved(open_access([e2]), [coffee, tea])).
test(a5_agreeing_completions)        :- belief(jar_open_same, karen, jar, 3, certified(tea, _)).
test(nested_max_karen_tea)           :- nested_belief(jar, max, karen, jar, 3, certified(tea, _)).
test(nested_without_absence_evidence):- nested_belief(jar_nest_open, max, karen, jar, 3, unresolved(_, _)).
test(true_answer_invalid_route)      :- verify(full, jar, belief(karen, jar, 3, tea, lookback(e2)), refuted(invalid_route(_)), _).
test(world_to_belief_leak_blocked)   :- verify(full, jar, belief(karen, jar, 3, coffee, world), refuted(epistemic_leakage), _).
test(world_to_belief_leak_no_bridge) :- verify(no_bridge, jar, belief(karen, jar, 3, coffee, world), verified, _).
:- end_tests(sec5_lookbacks).

:- begin_tests(sec7_revision).
r(C, T1, Out) :- revise(C, carlos, water_valve, 1, T1, Out, _).
test(hard_negative_retains)          :- r(valve_hn, 10, retain(closed)).
test(eq10_countermodel) :-
    verify(full, valve_hn, revised(carlos, water_valve, 1, 10, replace(open), abduce(open)),
           refuted(_), cert(counter_abduction, countermodel(_, M), _)),
    memberchk(alt_route, M), memberchk(flood, M), memberchk(v(water_valve, closed), M).
test(matched_positive_replaces)      :- r(valve_pos, 10, replace(open)).
test(other_characters_reading)       :- r(valve_other, 10, retain(closed)).
test(reading_after_cutoff)           :- r(valve_late, 10, retain(closed)).
test(reading_enters_later_proof)     :- r(valve_late, 12, replace(open)).
test(retraction_suspends)            :- r(valve_retr, 10, suspend).
test(before_retraction_retains)      :- r(valve_retr, 7, retain(closed)).
test(testimony_with_warrant)         :- revise(jar, karen, jar, 3, 4, replace(coffee), _).
test(testimony_without_warrant)      :- revise(jar_nt, karen, jar, 3, 4, retain(tea), _).
test(no_ca_ablation_promotes)        :- revise(no_ca, valve_hn, carlos, water_valve, 1, 10, replace(open), _).
test(eq11_prediction_from_belief)    :- verify(full, jar, predict(karen, 3, jar, pour_from_jar, belief), verified, _).
test(eq11_world_substitution_blocked):- verify(full, jar, predict(karen, 3, jar, brew_fresh_tea, world), refuted(_), _).
:- end_tests(sec7_revision).

:- begin_tests(sec4_legal).
test(table1, [forall(member(C-L-S-A, [compliance-0-0-1, underinclusion-0-1-0,
                                     overinclusion-1-0-0, noncompliance-1-1-1]))]) :-
    branch_verdict(C, letter, L), branch_verdict(C, spirit, S),
    coordinates(C, 0, coords(_, A, 0)).
test(carried_puppy_points) :-
    coordinates(overinclusion, 0, coords(1, 0, 0)),
    coordinates(overinclusion, 1, coords(0, 0, 1)).
test(approach_flip, [forall(leash_case(C, _))]) :- approach_flip_holds(C).
test(invented_exemption) :- check_exemption_claim(overinclusion, carried_dogs, refuted(missing_source(_))).
:- end_tests(sec4_legal).

:- begin_tests(appA_anamur).
test(s_not_entailed)    :- entail_status(anamur, [], s, not_entailed(W)), memberchk(x, W), \+ memberchk(s, W).
test(f_not_entailed)    :- entail_status(anamur, [], f, not_entailed(_)).
test(f_conditional_on_s):- entail_status(anamur, [s], f, conditional([s])).
test(f_from_not_x)      :- entail_status(anamur_sample, [], f, grounded).
test(motive_possible)   :- motive_status(anamur, advise_oil_free, face_saving, [],
                                         possible(_, [close_conversation, sincere_error]), _).
test(account_defeats_sincere_error) :-
    motive_status(anamur, advise_oil_free, face_saving, [k_m_notp], possible([wants_reassure], [close_conversation]), _).
test(categorical_refuted) :- verify(full, anamur, motive(advise_oil_free, face_saving, categorical, []), refuted(_), _).
test(possible_conditional):- verify(full, anamur, motive(advise_oil_free, face_saving, possible, []), conditional(_), _).
:- end_tests(appA_anamur).

:- begin_tests(sec8_agreement).
test(agreed_v1)          :- verified_agreement(agree, jar_rec, 5, verified_agreement(version(v1), _)).
test(objection_reopens)  :- verified_agreement(agree, jar_rec, 6, open(unresolved_objections(_))).
test(revision_needs_new_acceptance) :- verified_agreement(agree, jar_rec, 7, pending([karen, max], _)),
                                       matching_choices(agree, jar_rec, 7).
test(agreed_v2)          :- verified_agreement(agree, jar_rec, 9, verified_agreement(version(v2), _)).
test(withdrawal)         :- verified_agreement(agree, jar_rec, 10, pending([max], _)).
test(matching_but_invalid) :- matching_choices(agree_bad, r, 6),
                              verified_agreement(agree_bad, r, 6, open(invalid_proof(_))).
:- end_tests(sec8_agreement).
