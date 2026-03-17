import math

# GEOMETRY: rounded rectangular cross-section
width = 0.006
height = 0.003
r = 0.001

def get_area(width, height, r):
    return width * height - (4 - math.pi) * r**2

def get_wetted_perimeter(width, height, r):
    return 2 * (width + height) - 8 * r + 2 * math.pi * r

def get_hydraulic_diameter(width, height, r):
    A = get_area(width, height, r)
    P = get_wetted_perimeter(width, height, r)
    return 4 * A / P

area = get_area(width, height, r)
diameter = get_hydraulic_diameter(width, height, r)

# FLUID HELPERS

def get_velocity(Q, area):
    return Q / area

def get_reynolds(density, viscosity, Q, diameter, area):
    velocity = get_velocity(Q, area)
    return density * velocity * diameter / viscosity

def get_roughness(material):
    roughness_dict = {
        "aluminium": 1.5e-6,
        "copper": 1.5e-6,
        "plastic": 1.5e-6,
        "steel": 4.5e-5
    }
    return roughness_dict.get(material, 1.5e-6)

def get_friction_factor(Re, roughness, diameter):
    if Re <= 0:
        return 0.0
    if Re < 2300:
        return 64 / Re
    # Haaland approximation for turbulent flow
    return (-1.8 * math.log10(((roughness / diameter) / 3.7) ** 1.11 + 6.9 / Re)) ** -2

# PRESSURE LOSS CALCULATORS
def duct_pressure_loss(Q, density, viscosity, length, diameter, area, material, K=0.0):
    if Q <= 0:
        return 0.0

    roughness = get_roughness(material)
    velocity = get_velocity(Q, area)
    Re = get_reynolds(density, viscosity, Q, diameter, area)
    f = get_friction_factor(Re, roughness, diameter)

    dp_friction = f * (length / diameter) * (density * velocity**2 / 2)
    dp_minor = K * (density * velocity**2 / 2)

    return dp_friction + dp_minor

def branch_pressure_loss(Q, branch, density, viscosity):
    return duct_pressure_loss(
        Q,
        density,
        viscosity,
        branch["length"],
        branch["diameter"],
        branch["area"],
        branch["material"],
        branch.get("K", 0.0)
    )

# INVERT BRANCH PRESSURE LOSS
# Find q such that branch_pressure_loss(q) ~= dp_target
def solve_branch_flow_for_dp(dp_target, branch, density, viscosity, q_upper, tol=1e-8, max_iter=80):
    if dp_target <= 0:
        return 0.0

    q_low = 0.0
    q_high = q_upper

    # If even q_upper gives too little pressure drop, return q_upper
    if branch_pressure_loss(q_high, branch, density, viscosity) < dp_target:
        return q_high

    for _ in range(max_iter):
        q_mid = 0.5 * (q_low + q_high)
        dp_mid = branch_pressure_loss(q_mid, branch, density, viscosity)

        if abs(dp_mid - dp_target) < tol * max(dp_target, 1.0):
            return q_mid

        if dp_mid < dp_target:
            q_low = q_mid
        else:
            q_high = q_mid

    return 0.5 * (q_low + q_high)


# NETWORK SOLVER
# Branches are ordered from the PORT END to the FARTHEST END.
    # inlet_segment_lengths: lengths BETWEEN successive branch takeoffs on the inlet manifold
    # outlet_segment_lengths: lengths BETWEEN successive branch re-entries on the outlet manifold
    # inlet_lead_length: common section before first branch takeoff
    # outlet_tail_length: common section after last collection point to outlet port

def solve_sequential_manifold_network(
    Q_total,
    branches,
    density,
    viscosity,
    inlet_segment_lengths,
    outlet_segment_lengths,
    manifold_diameter,
    manifold_area,
    manifold_material="aluminium",
    inlet_lead_length=0.0,
    outlet_tail_length=0.0,
    tol=1e-5,
    max_iter=200,
    relaxation=0.5
):
    n = len(branches)

    if len(inlet_segment_lengths) != n - 1:
        raise ValueError("inlet_segment_lengths must have length N-1")
    if len(outlet_segment_lengths) != n - 1:
        raise ValueError("outlet_segment_lengths must have length N-1")

    # Initial guess: equal split
    q = [Q_total / n] * n

    for _ in range(max_iter):  
        # Inlet node pressures
        # node i = pressure where branch i leaves inlet manifold
        p_in = [0.0] * n
        dp_inlet_lead = duct_pressure_loss(
            Q_total, density, viscosity,
            inlet_lead_length, manifold_diameter, manifold_area,
            manifold_material, 0.0
        )
        p_in[0] = -dp_inlet_lead
        running_taken = 0.0
        for i in range(n - 1):
            running_taken += q[i]
            q_seg = Q_total - running_taken

            dp_seg = duct_pressure_loss(
                q_seg, density, viscosity,
                inlet_segment_lengths[i], manifold_diameter, manifold_area,
                manifold_material, 0.0
            )
            p_in[i + 1] = p_in[i] - dp_seg

        # Outlet node pressures
        # node i = pressure where branch i enters outlet manifold
        p_out = [0.0] * n
        dp_outlet_tail = duct_pressure_loss(
            Q_total, density, viscosity,
            outlet_tail_length, manifold_diameter, manifold_area,
            manifold_material, 0.0
        )
        p_out[0] = dp_outlet_tail

        for i in range(n - 1):
            q_seg = sum(q[i + 1:])
            dp_seg = duct_pressure_loss(
                q_seg, density, viscosity,
                outlet_segment_lengths[i], manifold_diameter, manifold_area,
                manifold_material, 0.0
            )
            p_out[i + 1] = p_out[i] + dp_seg

        # Update branch flows from local available pressure
        q_new = [0.0] * n
        dp_branch_targets = [0.0] * n

        for i in range(n):
            dp_available = p_in[i] - p_out[i]

            # Add a constant offset so all available dP values are positive.
            # Only pressure DIFFERENCES matter physically.
            dp_branch_targets[i] = dp_available

        dp_min = min(dp_branch_targets)
        dp_shift = 1.0 - dp_min if dp_min <= 0 else 0.0
        dp_branch_targets = [dp + dp_shift for dp in dp_branch_targets]

        for i in range(n):
            q_new[i] = solve_branch_flow_for_dp(
                dp_branch_targets[i],
                branches[i],
                density,
                viscosity,
                q_upper=Q_total
            )

        # Enforce continuity
        q_sum = sum(q_new)
        if q_sum <= 0:
            raise RuntimeError("Flow update failed: total branch flow became zero.")

        q_new = [qi * Q_total / q_sum for qi in q_new]

        # Relaxation for stability
        q_relaxed = [
            (1 - relaxation) * q[i] + relaxation * q_new[i]
            for i in range(n)
        ]

        err = max(abs(q_relaxed[i] - q[i]) / max(q[i], 1e-12) for i in range(n))
        q = q_relaxed

        if err < tol:
            # Recompute final node pressures and branch dP
            p_in = [0.0] * n
            p_out = [0.0] * n

            dp_inlet_lead = duct_pressure_loss(
                Q_total, density, viscosity,
                inlet_lead_length, manifold_diameter, manifold_area,
                manifold_material, 0.0
            )
            p_in[0] = -dp_inlet_lead

            running_taken = 0.0
            inlet_segment_dps = []
            for i in range(n - 1):
                running_taken += q[i]
                q_seg = Q_total - running_taken
                dp_seg = duct_pressure_loss(
                    q_seg, density, viscosity,
                    inlet_segment_lengths[i], manifold_diameter, manifold_area,
                    manifold_material, 0.0
                )
                inlet_segment_dps.append(dp_seg)
                p_in[i + 1] = p_in[i] - dp_seg

            dp_outlet_tail = duct_pressure_loss(
                Q_total, density, viscosity,
                outlet_tail_length, manifold_diameter, manifold_area,
                manifold_material, 0.0
            )
            p_out[0] = dp_outlet_tail

            outlet_segment_dps = []
            for i in range(n - 1):
                q_seg = sum(q[i + 1:])
                dp_seg = duct_pressure_loss(
                    q_seg, density, viscosity,
                    outlet_segment_lengths[i], manifold_diameter, manifold_area,
                    manifold_material, 0.0
                )
                outlet_segment_dps.append(dp_seg)
                p_out[i + 1] = p_out[i] + dp_seg

            branch_dps = [branch_pressure_loss(q[i], branches[i], density, viscosity) for i in range(n)]

            # Total system drop estimate from external inlet port to external outlet port
            # Use branch 0 as the near-port path reference
            total_dp = dp_inlet_lead + branch_dps[0] + dp_outlet_tail

            return {
                "branch_flows": q,
                "branch_pressure_drops": branch_dps,
                "inlet_node_pressures": p_in,
                "outlet_node_pressures": p_out,
                "inlet_lead_dp": dp_inlet_lead,
                "outlet_tail_dp": dp_outlet_tail,
                "inlet_segment_dps": inlet_segment_dps,
                "outlet_segment_dps": outlet_segment_dps,
                "estimated_total_pressure_drop": total_dp
            }

    raise RuntimeError("Sequential manifold solver did not converge.")

# MAIN
if __name__ == "__main__":
    density = 997
    viscosity = 0.00089
    Q_total = 0.01 / density   # m_dot = 0.01 kg/s

    # BRANCHES length = full branch path from inlet manifold takeoffto outlet manifold re-entry
    # K = total local losses in that branch
    branches = [
        {"length": 0.537, "diameter": diameter, "area": area, "material": "aluminium", "K": 4.8},
        {"length": 0.442, "diameter": diameter, "area": area, "material": "aluminium", "K": 4.8},
        {"length": 0.431, "diameter": diameter, "area": area, "material": "aluminium", "K": 4.8},
        {"length": 0.417, "diameter": diameter, "area": area, "material": "aluminium", "K": 4.8},
        {"length": 0.417, "diameter": diameter, "area": area, "material": "aluminium", "K": 4.8},
    ]

    # MANIFOLD SEGMENTS : For 5 branches we have 4 inlet segments and 4 outlet segments
    inlet_segment_lengths = [0.152, 0.102, 0.68, 0.05]
    outlet_segment_lengths = [0.1, 0.07, 0.05, 0.05]

    # COMMON LEAD / TAIL SECTIONS : before first takeoff and after final collection
    inlet_lead_length = 0.015
    outlet_tail_length = 0.015

    result = solve_sequential_manifold_network(
        Q_total=Q_total,
        branches=branches,
        density=density,
        viscosity=viscosity,
        inlet_segment_lengths=inlet_segment_lengths,
        outlet_segment_lengths=outlet_segment_lengths,
        manifold_diameter=diameter,
        manifold_area=area,
        manifold_material="aluminium",
        inlet_lead_length=inlet_lead_length,
        outlet_tail_length=outlet_tail_length,
        tol=1e-5,
        max_iter=200,
        relaxation=0.5
    )

    print(f"Area = {area:.6e} m^2")
    print(f"Hydraulic diameter = {diameter:.6e} m")

    print("\nBranch pressure drops:")
    for i, dp in enumerate(result["branch_pressure_drops"], start=1):
        print(f"Branch {i}: {dp:.2f} Pa")

    print(f"\nInlet lead pressure drop = {result['inlet_lead_dp']:.2f} Pa")
    print(f"Outlet tail pressure drop = {result['outlet_tail_dp']:.2f} Pa")

    print("\nInlet manifold segment drops:")
    for i, dp in enumerate(result["inlet_segment_dps"], start=1):
        print(f"Segment {i}: {dp:.2f} Pa")

    print("\nOutlet manifold segment drops:")
    for i, dp in enumerate(result["outlet_segment_dps"], start=1):
        print(f"Segment {i}: {dp:.2f} Pa")

    print(f"\nEstimated total pressure drop = {result['estimated_total_pressure_drop']:.2f} Pa")