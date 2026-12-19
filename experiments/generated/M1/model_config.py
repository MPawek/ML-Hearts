"""Observation variant selector shared by the training code and Hearts environment.

Choose exactly one active MODEL_VARIANT before training/evaluation.  The other
variants remain as commented alternatives for documenting the experiment.

This file allows selecting the architecture, but does not supply original
trained weights or prove reproduction of historical runs.
"""

# Select exactly ONE model. Commented alternatives are left for reference.
# MODEL_VARIANT = "M0"  # 115 features - current state only
MODEL_VARIANT = "M1"  # 172 features - M0 + completed-trick history and trick context
# MODEL_VARIANT = "M2a"  # 380 features - M1 + player-specific card history
# MODEL_VARIANT = "M2b"  # 184 features - M1 + public opponent void-suit inferences

OBS_DIMS = {
    "M0": 115,
    "M1": 172,
    "M2a": 380,
    "M2b": 184,
}
OBS_DIM = OBS_DIMS[MODEL_VARIANT]

# Safe, proposed filenames for NEW training runs. They do not claim to be the
# original filenames or checkpoints from the completed experiments.
# Existing weights can be evaluated by changing these names after verifying
# that the weights were trained with the selected representation.
WEIGHT_FILES = {
    "M0": ("portfolio_m0_policy.weights.h5", "portfolio_m0_value.weights.h5"),
    "M1": ("portfolio_m1_policy.weights.h5", "portfolio_m1_value.weights.h5"),
    "M2a": ("portfolio_m2a_policy.weights.h5", "portfolio_m2a_value.weights.h5"),
    "M2b": ("portfolio_m2b_policy.weights.h5", "portfolio_m2b_value.weights.h5"),
}
SAVE_PATH_POLICY, SAVE_PATH_VALUE = WEIGHT_FILES[MODEL_VARIANT]
