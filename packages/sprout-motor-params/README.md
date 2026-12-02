# sprout-motor-params

Motor constants for the Sprout robot's actuators: torque and electrical specs and limits, plus the
empirical bus-current model. Zero dependencies, so simulation, deployment and analysis code can
all depend on it.

```python
from sprout_motor_params import CURRENT_MODEL_COEFFS, MOTOR_PARAMETERS, bus_current

spec = MOTOR_PARAMETERS["motor-m"]
c = CURRENT_MODEL_COEFFS["motor-xl"]
i = bus_current(tau=10.0, omega=2.0, a=c.a, n=c.n, eta=c.eta, v_bus=spec["bus_voltage"])
```

## Fields

| Field | Meaning |
|---|---|
| `effort_limit` | Peak commanded torque limit (N·m) |
| `saturation_effort` | Torque at which the motor saturates (N·m) |
| `velocity_limit` | Max joint velocity (rad/s) |
| `rated_torque` | Continuous-rated torque (N·m) |
| `bus_voltage` | Nominal bus voltage (V) |
| `torque_constant` | Kt (N·m/A) |
| `winding_resistance` | Phase winding resistance (Ω) |
| `idle_current` | No-load current draw (A) |
| `armature` | Rotor armature inertia (reflected, kg·m²) |
| `mass_kg` | Motor mass (kg) |

## Bus-current model

`I = (a*|tau|^n + tau*omega * eta^(-sign(tau*omega))) / V_bus`. The `a`/`n` terms capture
inverter, copper and magnetic losses (the fitted exponent `n` is typically > 2), and `eta` flips
under regeneration. `CURRENT_MODEL_COEFFS` maps each `MOTOR_PARAMETERS` key to its fit.
