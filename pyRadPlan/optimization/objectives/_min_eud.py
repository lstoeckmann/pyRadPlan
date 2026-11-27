"""Minimum EUD objective."""

from typing import Annotated, Literal

from pydantic import Field, field_validator

import array_api_compat

from ...core.xp_utils.typing import Array

from ._objective import Objective, ParameterMetadata


class MinimumEUD(Objective):
    """
    Minimum equivalent uniform dose (EUD) objective.

    Squared penalty of the generalized EUD ``(mean(d^(1/k)))^k`` below a minimum. The exponent
    follows :class:`EUD`: ``k = 1/a`` with RayStation's ``a``, so the default ``k = -0.1`` is
    ``a = -10``. A negative ``k`` makes the EUD sensitive to cold spots, as intended for targets.

    Attributes
    ----------
    eud_min : float
        minimum EUD (below which we penalize)
    k : float
        EUD exponent, nonzero
    """

    name: Literal["Min EUD"] = "Min EUD"

    eud_min: Annotated[
        float,
        Field(default=30.0, ge=0.0, description="Minimum EUD below which the EUD is penalized."),
        ParameterMetadata(kind="reference"),
    ]
    k: Annotated[
        float,
        Field(default=-0.1, description="EUD exponent k = 1/a; must be nonzero."),
        ParameterMetadata(),
    ]

    @field_validator("k")
    @classmethod
    def _k_nonzero(cls, k: float) -> float:
        if k == 0.0:
            raise ValueError("The EUD exponent k cannot be zero.")
        return k

    def compute_objective(self, values: Array) -> Array:
        xp = array_api_compat.array_namespace(values)
        # Normalize to the minimum so that the negative power cannot overflow in float32.
        values = xp.clip(values, min=1e-6, max=None)
        scale = xp.min(values)
        eud = scale * xp.mean((values / scale) ** (1.0 / self.k)) ** self.k

        underdose = xp.clip(self.eud_min - eud, min=0.0, max=None)
        return underdose**2

    def compute_gradient(self, values: Array) -> Array:
        xp = array_api_compat.array_namespace(values)
        values = xp.clip(values, min=1e-6, max=None)
        scale = xp.min(values)
        mean_power = xp.mean((values / scale) ** (1.0 / self.k))
        eud = scale * mean_power**self.k
        eud_gradient = (
            mean_power ** (self.k - 1.0)
            * (values / scale) ** (1.0 / self.k - 1.0)
            / array_api_compat.size(values)
        )

        underdose = xp.clip(self.eud_min - eud, min=0.0, max=None)
        return -2.0 * underdose * eud_gradient
