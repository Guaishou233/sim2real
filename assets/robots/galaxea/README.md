# Robot descriptions

Robot descriptions and their supporting meshes, launch files, and configuration.

## Isaac Sim USD

Standalone USD assets generated from the local URDFs:

| Model | USD file | Moving joints |
| --- | --- | --- |
| LEMO dual arm with G1Z grippers | [`lemo_description/usd/LEMO.usd`](lemo_description/usd/LEMO.usd) | 12 revolute + 4 prismatic; 2 mimic followers |
| A1Z with G1Z gripper | [`a1z_description/a1z_g1z_description/usd/A1Z_G1Z.usd`](a1z_description/a1z_g1z_description/usd/A1Z_G1Z.usd) | 6 revolute + 2 prismatic; 1 mimic follower |
| A1Z bare flange | [`a1z_description/a1z_flange_description/usd/A1Z_Flange.usd`](a1z_description/a1z_flange_description/usd/A1Z_Flange.usd) | 6 revolute |

In Isaac Sim, use **File > Open** to view an asset by itself, or drag its USD file
from the Content Browser into an existing stage to add a reference. The default
prim is the robot root (`/LEMO`, `/A1Z_G1Z`, or `/A1Z_Flange`). Each USD embeds its
meshes and materials; it can be copied alone without the URDF or STL directories.

The assets use metres and Z up, a fixed base, convex-hull collisions and disabled
self-collision. Source link names, joint names, masses, centres of mass, inertias,
joint limits and mimic relationships are retained. Position drives use force mode
with stiffness 100 and damping 1 (SI units); these are initial simulation settings,
not tuned hardware controller gains. Only the leading finger joint of each
gripper needs a position command. Right fingers follow with multiplier -1.
Isaac Sim 6.2 uses `NewtonMimicAPI` for these relationships in PhysX as well.

Regenerate all three assets in the repository's Isaac Lab 3 / Isaac Sim 6.2 environment:

```bash
source scripts/env_paths.sh
export OMNI_KIT_ACCEPT_EULA=yes
"$SIMRL_PYTHON" scripts/convert_galaxea_usd.py
# Optional: regenerate one model only
"$SIMRL_PYTHON" scripts/convert_galaxea_usd.py --models A1Z_G1Z
```

Each USD has a neighbouring `*.validation.json` with source/output hashes and
structural validation results. All three assets also passed a 240-step, 120 Hz
Isaac Sim PhysX GPU run with finite states, a fixed base, arm motion and gripper
opening using only the leading finger's drive. The measured follower error was
below 0.001 mm. Results are in [`usd_runtime_validation.json`](usd_runtime_validation.json).
LEMO's estimated base mesh registration and the
inherited G1Z hardware-limit caveats are documented in the source package READMEs.

ROS package names have changed. Update downstream launch files, package dependencies,
`package://` paths, and Isaac Sim ROS package mappings to use the new names.

| Previous ROS package | Current ROS package |
| --- | --- |
| `A1_URDF_0607_0028` | `a1_description` |
| `a1x` | `a1x_description` |
| `a1y` | `a1y_description` |
| `A1Z_Flange` | `a1z_flange_description` |
| `A1Z_G1Z` | `a1z_g1z_description` |
| `r1_v2_1_0` | `r1_description` |
| `r1pro_urdf` | `r1pro_g1z_2026_description` |
| `lemo_description` | `lemo_description` |

Robot Arm:
- [A1Z URDF](./a1z_description/)
- [A1X URDF](./a1x_description/)
- [A1Y URDF](./a1y_description/)
- [A1 URDF](./a1_description/)

Robot:
- [LEMO URDF](./lemo_description/)
- [R1 Pro 2026 URDF](./r1pro_description/r1pro_g1z_2026_description/)
- [R1 Lite 2026 URDF](./r1lite_description/urdf_r1lite_2026/)
- [R1 PRO 2025 URDF](./r1pro_description/urdf_r1pro_2025.urdf)
- [R1 Lite 2025 URDF](./r1lite_description/urdf_r1lite_2025.urdf)
- [R1 URDF](./r1_description/)
