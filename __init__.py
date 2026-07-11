"""voiceclone — quality-driven, incremental voice-cloning pipeline.

A thin orchestration layer over pretrained zero-shot TTS (XTTS-v2). The value
this package adds over raw TTS is:

  1. Incremental reference enrollment with automatic quality gating/selection
     (short clips added one-by-one only improve the clone when they actually help).
  2. A critic that *measures* clone quality (speaker similarity + intelligibility
     + prosody distance) and a search loop that optimizes generation against it.

See the approved plan / README for the full architecture.
"""

__version__ = "0.1.0"
