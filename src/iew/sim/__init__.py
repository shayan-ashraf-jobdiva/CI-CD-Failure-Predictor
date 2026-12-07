"""Instrumented demo service, load generator, fault injection and metric collection.

Purpose: generate *our own* labelled operational data, with gradual degradations that behave
like real production incidents (resource exhaustion, saturation, dependency slowdowns), so
the early-warning claim can be tested on data we control. See README, section "Simulated fleet".
"""
