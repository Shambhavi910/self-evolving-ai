"""8.3 Evolutionary Discovery Engine.

Public API::

    from src.discovery import (
        SearchSpace, DiscoveryConfig, EvolutionaryDiscoveryEngine, seeds_from_policy, load_policy,
    )
"""

from .candidate import Candidate
from .engine import DiscoveryConfig, EvolutionaryDiscoveryEngine, seeds_from_policy
from .operators import crossover, mutate
from .proposers import LLMProposer, ProposalContext, apply_hint
from .search_space import GeneSpec, SearchSpace, genome_hash, load_policy

__all__ = [
    "Candidate",
    "DiscoveryConfig",
    "EvolutionaryDiscoveryEngine",
    "GeneSpec",
    "LLMProposer",
    "ProposalContext",
    "SearchSpace",
    "apply_hint",
    "crossover",
    "genome_hash",
    "load_policy",
    "mutate",
    "seeds_from_policy",
]
