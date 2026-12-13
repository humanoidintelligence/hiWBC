"""``manager_policy``: a policy exported by a manager-based trainer (mjlab), observation from its metadata."""

from .controller_manager_policy import (  # noqa: F401
    REQUIRED_KEYS,
    ManagerPolicyController,
    ManagerSpec,
    MetadataError,
    ObsTerm,
    TermFn,
    TermSpec,
    parse_metadata,
    register_obs_term,
)
