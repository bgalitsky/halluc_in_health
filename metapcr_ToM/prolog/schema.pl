% ============================================================================
% schema.pl -- case-scoped evidence record (paper Section 3, "Gamma")
%
% Every fact carries a case identifier C, so object and action references are
% local to the case (Section 3) and many cases can be loaded at once.
% ============================================================================

:- dynamic
    event/6,          % event(C, EventId, Actor, Object, Value, Time)     <i,b,o,v,tau>
    visible/4,        % visible(C, Observer, Actor, Time)                 Visible(a,b_e,tau_e)
    perceptible/3,    % perceptible(C, Observer, EventId)                 EffectPerceptible(a,e)
    access_open/3,    % access_open(C, Observer, EventId)                 access unresolved (A5)
    prior/6,          % prior(C, Agent, Object, Value, Time, WarrantId)   B_{a,t0} p_v0
    domain/3,         % domain(C, Object, Values)                         D_q
    constraint/2,     % constraint(C, Formula)                            domain rules in T
    cue/5,            % cue(C, Agent, CueId, ReceiptTime, Literals)       licensed premises (A1/A2)
    warrant/7,        % warrant(C, Id, Antecedent, Clearance, Obj, Val, Priority)   (A3)
    testimony/7,      % testimony(C, Speaker, Listener, Obj, Val, ReceiptT, EventT)
    trusted/3,        % trusted(C, Listener, Speaker)                     testimony warrant
    retraction/4,     % retraction(C, Agent, WarrantId, ReceiptT)         Undercut(q, v0)
    motive_rule/4,    % motive_rule(C, Hypothesis, Action, ContextFormula)
    intends/3,        % intends(C, Agent, Goal)
    policy/5,         % policy(C, Object, Value, Goal, Action)            Select_pi(phi,g,c)=alpha
    legal_fact/2,     % legal_fact(C, Atom)
    legal_rule/3,     % legal_rule(C, Branch(letter|spirit), ViolationFormula)
    rule_source/2,    % rule_source(C, SourceClaim)
    proposal/5,       % proposal(C, Record, Version, Conclusion, ProofGoal)
    team/3,           % team(C, Record, Agents)
    objection/5,      % objection(C, ObjId, Record, Version, RaisedT)
    resolved/3,       % resolved(C, ObjId, ResolvedT)
    accepts/5,        % accepts(C, Agent, Record, Version, T)
    withdraws/5,      % withdraws(C, Agent, Record, Version, T)
    revised_to/5.     % revised_to(C, Record, OldVersion, NewVersion, T)

:- discontiguous
    event/6, visible/4, perceptible/3, access_open/3, prior/6, domain/3,
    constraint/2, cue/5, warrant/7, testimony/7, trusted/3, retraction/4,
    motive_rule/4, intends/3, policy/5, legal_fact/2, legal_rule/3,
    rule_source/2, proposal/5, team/3, objection/5, resolved/3, accepts/5,
    withdraws/5, revised_to/5.

:- multifile
    event/6, visible/4, perceptible/3, access_open/3, prior/6, domain/3,
    constraint/2, cue/5, warrant/7, testimony/7, trusted/3, retraction/4,
    motive_rule/4, intends/3, policy/5, legal_fact/2, legal_rule/3,
    rule_source/2, proposal/5, team/3, objection/5, resolved/3, accepts/5,
    withdraws/5, revised_to/5.
