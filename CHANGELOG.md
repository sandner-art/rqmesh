# Changelog

This project follows [semantic versioning](https://semver.org/); before 1.0 the API may change in minor versions.

## 0.1.0 — unreleased

First public version, carved out of thirteen internal research rounds.

- Edge-ring simplification with 3-1 and gentle (4-2, 5-3, 6-4) strip transitions, QEM placement, symmetry, UVs.
- Isolation loops: openings, isolating rings, protected loops around eyes, mouths and selected regions.
- Pole fixing with refills, a trial cache (2.2x faster) and guarded isolation rings.
- Base-cage recovery for Catmull-Clark, simple, Loop and midpoint subdivision, with creases and UVs.
- Structure analysis and workflow recommendation.
- Scale-matched cross fields for sculpts, with automatic setting selection.
- NumPy-only operation (Blender's Python); SciPy used when available.
- Partial base-cage recovery after topology edits (`partial.unsubdivide_partial`): peels what is still a subdivision
  grid, keeps extrudes, insets and cuts, and stitches the two without T-junctions.
- Skin weights as a surface field (`skin.SkinField`): weights carried to new vertices by barycentric interpolation on
  the closest source triangle, and joint-aware ring removal (`adaptive_simplify(skin=..., joint_deg=...)`) that keeps
  the loops where bones blend.
- Rigging of rigid-part models (`rigid_rig.analyze`): parts (pieces, welded pieces split at concave creases, details
  merged), joints with kind, pivot and axis from pins, spheres, rods in sleeves, turntables, hinge lines and rails,
  pistons, helper geometry, and the bone hierarchy. NumPy-only.
- UVs from structure (`uvlayout`): values carried down the subdivision levels (`push_corners`, `panels`), cage
  layouts ('panels', 'patches' traced from poles, n-gons and creases), a shape-aware part unwrap (`part_uvs`), and
  `uv_metrics` (angle and density distortion, seams, islands, flips, grain). `subdiv.unsubdivide(trace=...)` records
  the levels.
- `uvlayout.merge_charts` (merge while a disc with little curvature inside), `uvlayout.trim_layout` (strips onto
  trim-sheet bands), and the new `masks` module (wear and cavity by area share, midpoint-displacement variation
  through the recovered levels, diffusion noise).
- `uvlayout.trim_layout(group=True)` joins adjacent strips by dynamic programming; `masks.exposure` (ambient
  occlusion by rays through a voxel grid of the solid) and `masks.vertex_normals`.
- `partial.unsubdivide_partial`: scheme 'cc_limit' (Catmull-Clark with Blender's *Use Limit Surface*), fitted
  through the limit stencils at the first level, so the cage comes back exactly from limit-surface meshes.
