"""Opt-in rank-aware graph descriptor diagnostics for DeepEP integration."""
import json
import os
import torch
_sequence = 0

def trace_graph_replay(phase, desc):
    global _sequence
    if os.getenv("DEEPEP_GRAPH_TRACE") != "1":
        return
    _sequence += 1
    print("DEEPEP_GRAPH_CALL " + json.dumps({"rank": torch.distributed.get_rank(), "seq": _sequence, "phase": phase, "tokens": desc.num_tokens, "reqs": desc.num_reqs, "desc": str(desc)}), flush=True)
