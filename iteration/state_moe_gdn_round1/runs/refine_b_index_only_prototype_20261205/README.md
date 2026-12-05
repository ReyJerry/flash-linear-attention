# B index-only scan prototype

This isolated prototype carries only `Z=S[..., :r]` through the write-only boundary scan and reuses compact write metadata plus the official GDN chunk transition. CPU output matches the full boundary projection exactly. The H20 BF16 path is finite at real dk64/dv128 and has low peak memory, but its current Python/metadata organization is too slow for formal training. The existing Boundary path remains the formal candidate path until a faster fused dispatch/backward is available.
