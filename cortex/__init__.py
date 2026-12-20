"""
CortexRuntime V2: Autonomous Zero-Latency Conversational Intelligence Engine.
"""

from cortex.v2.audio.co_synthesis import UnifiedCoSynthesisMesh
from cortex.v2.engine.anticipator import CausalAnticipator
from cortex.v2.memory.hyperdimensional import HolographicMemoryMesh, HyperVector10k
from cortex.v2.synapse import Synapse
from cortex.v2.types import CausalHypothesis, CoSynthesisFrame

__version__ = "2.0.0"
__all__ = [
    "CausalAnticipator",
    "CausalHypothesis",
    "CoSynthesisFrame",
    "HolographicMemoryMesh",
    "HyperVector10k",
    "Synapse",
    "UnifiedCoSynthesisMesh"
]
