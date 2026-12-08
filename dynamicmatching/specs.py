from functools import partial

import jax.numpy as jnp

from .bellman import conditional_kl_loss, joint_kl_loss
from .entry import annual_entry, empirical_spec, endogenous_entry, unit_entry
from .helpers import M, MS, Mcal, MScal, MScaltrend, MStrend, Flows
from .helpers import masksM, masksMS, netM, netMS, netMStrend, psiM, psiMS
from .reporting import format_entry_losses, no_fit_report, no_fit_text, report_entry


theta_m = jnp.concatenate((jnp.full(3, 0.1), psiM()))
theta_ms = jnp.concatenate((jnp.full(7, 0.1), psiMS()))
theta_ms_trend = jnp.concatenate((theta_ms[:5], jnp.zeros(5), theta_ms[5:]))
empirical = (empirical_spec, 0, no_fit_text, no_fit_report)
endogenous = (endogenous_entry, 1, format_entry_losses, report_entry)
annual_years = range(2001, 2020)  # January 2020 closes the last fitted interval.
annual = (partial(annual_entry, years=annual_years), 1, format_entry_losses,
          partial(report_entry, fit_labels=annual_years))


def annual_spec(flows):
    return ("MS", 3, masksMS, MS, 13,
            jnp.concatenate((theta_ms, jnp.array([2.5, 0.0]))),
            range(1999, 2021), False, netMS, 7, annual,
            flows, conditional_kl_loss, 0.95)


# (data, state dim, masks, model, par dim, initial pars, years, train0,
#  network map, network pars, entry callbacks, flows, KL, discount)
specs = {
    "M":
        ("M", 2, masksM, M, 4, theta_m,
         range(1999, 2021), False, netM, 3, empirical,
         Flows.Off, conditional_kl_loss, 0.95),
    "MS":
        ("MS", 3, masksMS, MS, 11,
         theta_ms, range(1999, 2021), False, netMS, 7, empirical,
         Flows.Off, conditional_kl_loss, 0.95),
    "MSentry":
        ("MS", 3, masksMS, MS, 13,
         jnp.concatenate((theta_ms, jnp.array([2.5, 0.0]))),
         range(1999, 2021), False, netMS, 7, endogenous,
         Flows.Off, conditional_kl_loss, 0.95),
    "MSentryunit":
        ("MS", 3, masksMS, MS, 12,
         jnp.concatenate((theta_ms, jnp.array([2.5]))),
         range(1999, 2021), False, netMS, 7, (unit_entry, *endogenous[1:]),
         Flows.Off, conditional_kl_loss, 0.95),
    "Mentryannualprop":
        ("M", 2, masksM, M, 6,
         jnp.concatenate((theta_m, jnp.array([2.5, 0.0]))),
         range(1999, 2021), False, netM, 3, annual,
         Flows.Proportional, conditional_kl_loss, 0.95),
    "MSentryannual": annual_spec(Flows.Off),
    "MSentryannualprop": annual_spec(Flows.Proportional),
    "MSentryjoint":
        ("MS", 3, masksMS, MS, 13,
         jnp.concatenate((theta_ms, jnp.array([2.5, 0.0]))),
         range(1999, 2021), False, netMS, 7, endogenous,
         Flows.Off, joint_kl_loss, 0.95),
    "MStrend":
        ("MS", 3, masksMS, MStrend, 16, theta_ms_trend,
         range(1999, 2021), False, netMStrend, 12, empirical,
         Flows.Off, conditional_kl_loss, 0.95),
    "MStrendentryannualprop":
        ("MS", 3, masksMS, MStrend, 18,
         jnp.concatenate((theta_ms_trend, jnp.array([2.5, 0.0]))),
         range(1999, 2021), False, netMStrend, 12, annual,
         Flows.Proportional, conditional_kl_loss, 0.95),
    "Mcal":
        ("M", 2, masksM, Mcal, 2+1, None,
         range(1999, 2021), False, netM, 3, empirical,
         Flows.Off, conditional_kl_loss, 0.95),
    "MScal":
        # 2026-10-02: One fixed reference scale leaves two estimated type scales.
        ("MS", 3, masksMS, MScal, 5+2, None,
         range(1999, 2021), False, netMS, 7, empirical,
         Flows.Off, conditional_kl_loss, 0.95),
    "MScaltrend":
        # 2026-10-06: Fresh coefficients and zero initial slopes; all trends remain free.
        ("MS", 3, masksMS, MScaltrend, 10+2,
         5 * [0.1] + 5 * [0.0] + 2 * [0.1],
         range(1999, 2021), False, netMStrend, 12, empirical,
         Flows.Off, conditional_kl_loss, 0.95)
}
