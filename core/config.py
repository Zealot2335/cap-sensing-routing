"""All tunable parameters of the routing pipeline live here."""

CFG = dict(
    # --- geometry / region ---------------------------------------------
    wiring_margin=70.0,      # base band: 50 mm wiring + 20 mm guard
    mounting_expand=30.0,    # geodesic grow of the mounting face
    bottom_exclude=80.0,     # no routing below this height above the base
    exclude_mounting=True,
    sense_dir=(0.82, 0.57, 0.0),   # "front" direction for one-sided modes

    # --- curve families ---------------------------------------------------
    max_drive=14,            # Tx channels used
    max_sense=14,            # Rx channels used
    n_candidates=40,         # candidate curves sampled per family
    helix_deg=30.0,          # how far the Rx helices wrap
    rotate_deg=50.0,         # used by the rotated-family mode
    method="manual",         # manual | outer | biased | even | ilp | rings
    one_sided=False,
    front_share=1.0,
    window_deg=120.0,

    # hand-picked curves (indices into the candidate lists)
    manual_tx=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25],
    manual_rx=[0, 3, 6, 9, 12, 15, 18, 21, 27, 30, 32, 33, 35, 36, 37],

    # --- optimisation -----------------------------------------------------
    coverage_samples=180,
    ilp_time=20.0,
    pad_offset=6.0,          # pad centre is this far along its own trace
    pad_d_min=12.0,          # minimum spacing between electrode pads
    avoid_lead=True,         # keep electrode pads off the leads and free ends

    # --- stencil geometry ---------------------------------------------------
    trace_w=2.5,             # copper trace width   [mm]
    pad_r=3.0,               # electrode pad radius [mm]  (D6)
    end_pad_r=3.0,           # solder pad radius    [mm]  (D6)
    landmark_r=1.0,          # alignment dot radius [mm]  (D2)
    lead_mm_tx=30.0,         # solder lead length, Tx family [mm]
    lead_mm_rx=45.0,         # solder lead length, Rx family [mm]
    max_piece=200.0,         # split longer traces into pieces of this size
    sheet_w=290.0,           # cutting mat
    sheet_h=290.0,
    sheet_gap=4.0,           # gap between pieces on the mat
    nest_cell=0.8,           # nesting raster resolution

    # --- 3D shell -----------------------------------------------------------
    shell_offset=2.0,
    shell_thick=1.0,
    shell_hole_margin=0.6,
)
