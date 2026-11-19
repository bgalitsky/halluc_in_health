% ============================================================================
% metapcr.pl -- loader for the MetaPCR mental-state verifier
%   swipl -q prolog/metapcr.pl <case-files> ...
% ============================================================================

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).
:- use_module(library(yall)).

:- ensure_loaded(logic).
:- use_module(logic).
:- ensure_loaded(schema).
:- ensure_loaded(epistemic).
:- ensure_loaded(revision).
:- ensure_loaded(abduction).
:- ensure_loaded(legal_agreement).
:- ensure_loaded(verifier).
