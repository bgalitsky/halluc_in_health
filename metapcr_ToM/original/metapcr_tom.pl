% ============================================================================
% MetaPCR-Inspired Heterogeneous Theory of Mind (ToM) Verifier in SWI-Prolog
% Combines:
%   1. Temporal Logic (Event chronology & causal state persistence)
%   2. Modal / Epistemic Logic (Visibility, binding lookbacks, beliefs, knowledge)
%   3. Abductive & Counter-Abductive Reasoning (Inferring hidden motives)
%   4. Defeasible Reasoning (Belief revision, undercutting, and suspension)
%   5. Cross-Logic Bridges (Preserving agent, time, scope, and epistemic force)
% ============================================================================

:- module(metapcr_tom, [
    world_state/3,
    has_access/2,
    binding_lookback/4,
    believes/4,
    knows/4,
    abduce_motive/4,
    counter_abduce/4,
    revise_belief/4,
    bridge_transfer/5,
    verify_claim/3
]).

:- multifile event/5.          % event(EventID, Actor, Object, Value, Time)
:- multifile visible/3.        % visible(Observer, Actor, Time)
:- multifile perceptible/2.    % perceptible(Observer, EventID)
:- multifile prior_belief/4.   % prior_belief(Agent, Object, Value, Time)
:- multifile testimony/4.      % testimony(Speaker, Listener, Prop, ReceiptTime)
:- multifile trusted_source/2. % trusted_source(Listener, Speaker)
:- multifile retraction/3.     % retraction(Agent, Object, ReceiptTime)
:- multifile motive_rule/3.    % motive_rule(Hypothesis, ContextList, ObservableAction)
:- multifile domain_rule/2.    % domain_rule(Premises, Conclusion)

% ============================================================================
% 1. TEMPORAL LOGIC: Event Chronology & World-State Derivation
% ============================================================================

% world_state(+Object, +QueryTime, -Value)
% Finds the latest actual assignment to Object at or before QueryTime,
% independent of any observer's perspective.
world_state(Object, QueryTime, Value) :-
    findall(Time-Val,
            (event(_, _, Object, Val, Time), Time =< QueryTime),
            Pairs),
    Pairs \= [],
    keysort(Pairs, Sorted),
    last(Sorted, _-Value).

% ============================================================================
% 2. MODAL / EPISTEMIC LOGIC: Visibility & Proof-Carrying Lookbacks
% ============================================================================

% has_access(+Agent, +EventID)
% Certifies whether Agent observed EventID via direct perception or self-action.
has_access(Agent, EventID) :-
    event(EventID, Agent, _, _, _), !.
has_access(Agent, EventID) :-
    event(EventID, Actor, _, _, Time),
    visible(Agent, Actor, Time),
    perceptible(Agent, EventID).

% binding_lookback(+Agent, +Object, +QueryTime, -SelectedEventID)
% Selects the most recent event affecting Object up to QueryTime that Agent accessed.
binding_lookback(Agent, Object, QueryTime, SelectedEventID) :-
    findall(Time-EventID,
            (   event(EventID, _, Object, _, Time),
                Time =< QueryTime,
                has_access(Agent, EventID)
            ),
            Eligible),
    Eligible \= [],
    keysort(Eligible, Sorted),
    last(Sorted, _-SelectedEventID).

% believes(+Agent, +Object, +Value, +QueryTime)
% Derives Agent's belief at QueryTime using accessible history or inertia prior.
believes(Agent, Object, Value, QueryTime) :-
    binding_lookback(Agent, Object, QueryTime, EventID), !,
    event(EventID, _, Object, Value, _).
believes(Agent, Object, Value, QueryTime) :-
    \+ binding_lookback(Agent, Object, QueryTime, _),
    prior_belief(Agent, Object, Value, T0),
    T0 =< QueryTime.

% knows(+Agent, +Object, +Value, +QueryTime)
% Veridical knowledge requires both a justified belief and actual world truth.
knows(Agent, Object, Value, QueryTime) :-
    believes(Agent, Object, Value, QueryTime),
    world_state(Object, QueryTime, Value).

% ============================================================================
% 3. ABDUCTIVE & COUNTER-ABDUCTIVE REASONING: Hidden Motives & Explanations
% ============================================================================

% abduce_motive(+Agent, +Action, +Context, -Hypothesis)
% Proposes an explanatory hypothesis for an observed action given an epistemic context.
abduce_motive(Agent, Action, Context, Hypothesis) :-
    motive_rule(Hypothesis, RequiredContext, Action),
    check_context(Agent, RequiredContext, Context).

check_context(_, [], _).
check_context(Agent, [Cond|Rest], Context) :-
    (   member(Cond, Context)
    ;   call(Cond)
    ),
    check_context(Agent, Rest, Context).

% counter_abduce(+Agent, +Action, +ProposedHyp, -RivalHypotheses)
% Searches for independently admissible competing explanations that defeat
% a categorical attribution of ProposedHyp.
counter_abduce(Agent, Action, ProposedHyp, RivalHypotheses) :-
    findall(Rival,
            (   motive_rule(Rival, ReqCtx, Action),
                Rival \= ProposedHyp,
                check_context(Agent, ReqCtx, [])
            ),
            Rivals),
    sort(Rivals, RivalHypotheses).

% ============================================================================
% 4. DEFEASIBLE REASONING: Belief Revision, Undercutting & Suspension
% ============================================================================

% revise_belief(+Agent, +Object, +QueryTime, -RevisionOutcome)
% Implements MetaPCR revision transitions:
%   - replace(NewVal) : Direct accessible evidence or warranted testimony overrides prior
%   - suspend         : Retraction undercuts prior without a replacement value
%   - retain(OldVal)  : Ambiguous cues fail to defeat prior (inertia holds)
revise_belief(Agent, Object, QueryTime, replace(NewVal)) :-
    binding_lookback(Agent, Object, QueryTime, EventID),
    event(EventID, _, Object, NewVal, _), !.

revise_belief(Agent, Object, QueryTime, replace(NewVal)) :-
    testimony(Speaker, Agent, state(Object, NewVal), T_rec),
    T_rec =< QueryTime,
    trusted_source(Agent, Speaker), !.

revise_belief(Agent, Object, QueryTime, suspend) :-
    retraction(Agent, Object, T_ret),
    T_ret =< QueryTime,
    \+ binding_lookback(Agent, Object, QueryTime, _), !.

revise_belief(Agent, Object, QueryTime, retain(OldVal)) :-
    prior_belief(Agent, Object, OldVal, T0),
    T0 =< QueryTime.

% ============================================================================
% 5. CROSS-LOGIC BRIDGES & PROOF CERTIFICATES
% ============================================================================

% bridge_transfer(+SourceLogic, +TargetLogic, +Judgment, +Assumptions, -CertifiedStep)
% Enforces preservation conditions across heterogeneous logics so hypotheses
% and beliefs are never silently promoted to established world facts.
bridge_transfer(epistemic, legal_or_action, believes(A, O, V, T), Assumptions,
                certified(epistemic_to_action, believes(A, O, V, T), scope(A, T), Assumptions)) :-
    believes(A, O, V, T).

bridge_transfer(abductive, pragmatic_answer, possible_motive(A, Hyp, T), Assumptions,
                certified(abductive_qualified, possible(Hyp), scope(A, T), [admissible_hypothesis(Hyp)|Assumptions])) :-
    Hyp =.. [_|_].

bridge_transfer(defeasible, epistemic, revise_belief(A, O, T, replace(V)), Assumptions,
                certified(defeasible_to_epistemic, believes(A, O, V, T), scope(A, T), Assumptions)) :-
    revise_belief(A, O, T, replace(V)).

% verify_claim(+Claim, -Status, -Certificate)
% Top-level audit entry point returning grounded, conditional, or refuted status.
verify_claim(world_state(O, T, V), verified_world_fact, cert(temporal, O, T, V)) :-
    world_state(O, T, V), !.

verify_claim(believes(A, O, V, T), Status, cert(epistemic, A, O, T, V, Source)) :-
    (   binding_lookback(A, O, T, EvID)
    ->  event(EvID, _, O, V, _),
        Status = verified_belief,
        Source = lookback(EvID)
    ;   prior_belief(A, O, V, T0), T0 =< T
    ->  Status = verified_belief,
        Source = prior_inertia(T0)
    ), !.

verify_claim(motive(A, Action, Hyp, T), Status, cert(abductive, A, Action, Hyp, T, Rivals)) :-
    abduce_motive(A, Action, [], Hyp),
    counter_abduce(A, Action, Hyp, Rivals),
    (   Rivals == []
    ->  Status = verified_unique_motive
    ;   Status = conditional_motive_with_rivals
    ), !.

verify_claim(Claim, refuted_or_unwarranted, cert(failed, Claim)).
