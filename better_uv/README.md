# Better UV (v3.0.0)

**Better UV** is a Blender 5.0+ extension by **Naho Studio** for fast, clean UV unwrapping, interactive 3D edge-loop tracing, stretch reduction, UDIM/material packing, Trim Sheets, and visual UV inspection.

- **Blender Version:** 5.0.0+
- **License:** GNU General Public License v3.0 or later (`SPDX:GPL-3.0-or-later`)
- **Dependencies:** None (uses only Blender's built-in Python & NumPy)

---

## Installation

1. Download `better_uv-v3.0.0.zip` (do **not** extract it).
2. In Blender, open **Edit → Preferences → Get Extensions**.
3. Click the top-right dropdown (**∨**) and choose **Install from Disk...**.
4. Select `better_uv-v3.0.0.zip` and enable **Better UV**.
5. Open the sidebar (`N`) in the **3D Viewport** or **UV Editor** and select the **Better UV** tab.

---

## Quick Start

### 1. Unwrap & Rectify
- **Smart Unwrap:** One-click automatic unwrapping for both organic characters/heads and hard-surface meshes. Click repeatedly on the same selection to cycle through **12 distinct layouts** (e.g., *Auto Smart*, *Crown Relief*, *Angle-Based Pelt*, *Single-Piece Torso*, *Mid-Limb Split*, *Whole Limbs*, *Anatomical Detail*, *Conformal Pelt*). Use the reset button (`↺`) to return to `1/12`.
  - **AO:** Guides seams into recessed ambient-occlusion creases.
  - **Int:** Detects and separates enclosed internal cavities.
  - **Protect / Attract Zones:** Paint Blue (*Protect*) faces to keep automatic seams away from hero areas (faces, fronts) or Orange (*Attract*) faces to pull seams into hidden regions.
- **Select / Edges Mode:** Interactive 3D UV island creation with live UV Grid preview, non-destructive Undo/Redo, and persistent green island borders.
- **Rectify & Editing:**
  - **Follow Quads / No Circles:** Rectifies quad islands into clean orthogonal grids (optionally skipping circular islands).
  - **Straighten / Straighten & Relax:** Aligns selected UV edge chains strictly along H/V axes, with optional flip-free neighbor relaxation.
  - **Stitch / Weld:** Aligns, matches scale, and welds split UV seam edges.
  - **Min Stretch & Relax:** Flip-free SLIM area/angle stretch optimization (with pinned borders for Relax).
  - **Boost Res + / Reduce Res -:** Adjusts local texel resolution on a selected sub-region inside an island without breaking seams.
  - **Pin / Unpin, Seams from UVs, Clear Seams.**

### 2. Scale, Texel Density & Orient
- **Better Average Scale:** Equalizes world-space texel density across selected or all islands (accounts for unapplied/non-uniform object scale and non-square map aspect ratios: `1:1`, `2:1`, `1:2`, `4:1`, `1:4`).
- **Get / Set Texel Density (`px/m`):** Sample and apply exact target texel density at the active map resolution (`512` to `8K`).
- **Orient:** Align islands automatically (`Auto`), `H`, `V`, or `World Up` (+Z).
- **Stack Similar & Symmetrize:** Stack matching/mirrored islands and mirror selections or UVs across `X`, `Y`, or `Z`.

### 3. Pack Islands
- **Start Smart Pack / Quick Pack:** High-density zero-overlap packing with concave-pocket nesting.
- **Modes:** `All` (single tile or multi-tile **UDIM 1–10**), `By Mat` (per-material 0–1 or dedicated UDIM per material), and `To Free` (pack selected islands into free space around frozen unselected islands).
- **Options:** Real pixel (`px`) or raw `UV` padding, `Rotate UVs`, `Keep Scale`, `Keep Stacked`, `Pixel Snap`, and `Boost Small Islands`.

### 4. Trim Sheets & Auto Hotspot
- **Generators:** One-click `Mixed`, `4 Strips`, custom `Cols × Rows Grid`, manual `Add`, or `From UV` capture from selected islands.
- **Overlay:** Live color-coded UV Editor guide showing trim bounds, names, `[T]` tiling tags, and inner pixel margins.
- **Fit to Trim & Auto Hotspot:** Fit selected islands into the active trim (`Fit`, `Fill`, `Tile`) or auto-match every island to its best trim by aspect ratio and world area.

### 5. Check & Visual Overlays
- **UV Checker:** Non-destructive `UV Grid` / `Color Grid` preview (`1K`, `2K`, `4K`) directly in Edit Mode with one-click material restore.
- **Stretch Overlay:** Toggle Blender's Area/Angle UV distortion view.
- **Texel Map:** Real-time 3D & UV texel density heatmap (`Median` or `Target px/m`) that refreshes automatically after UV operations.
- **Padding Overlay:** Real pixel bleed halo and tile-border overflow alerts (auto-refreshes after edits).
- **UV Hover:** Live seam-pair twin preview and under-cursor quick actions in the UV Editor.
- **Inspectors:** Fast selection of `Flipped`, `Overlaps` (NumPy-accelerated), and `Zero-Area` faces.

### 6. Presets & Preferences
- Switch between built-in production presets (**Game 2K**, **Hero 4K**, **UDIM 4K**, **Mobile 1K**) or save your own custom presets from the top toolbar.
- Customize **Pie Menu shortcuts**, **Edges Mode overlay colors & line width**, **Texel Heatmap opacity**, and **default map size / padding** (auto-applied to new unsaved scenes) in **Edit → Preferences → Extensions → Better UV**.

---

## Keyboard Shortcuts

### Global (Edit Mode — UV Editor & 3D Viewport)
| Shortcut | Action |
| :--- | :--- |
| `Alt + Right Click` | Open contextual **Better UV Pie Menu** (customizable in Preferences) |

### Edges Mode (3D Interactive Edge Tracing)
| Shortcut | Action |
| :--- | :--- |
| `Left Click` | Start line or trace clean quad-flow path from last anchor |
| `Double-Click` / `Alt + Left Click` | Trace full quad edge loop |
| `Right Click` | Release active line anchor to start a new disconnected chain |
| `Ctrl + Left Click` | Delete hovered drawn line (yellow) or created island border/slit (green) |
| `Enter` / `U` | Create UV island from enclosed region |
| `I` | Flip enclosed side (works on preview and right after auto-create) |
| `Alt + X` | Toggle Live Symmetry ON/OFF |
| `Alt + A` | Clear currently drawn yellow lines |
| `Backspace` | Remove enclosed faces from accepted islands & restore initial UVs |
| `Alt + H` | Reveal hidden faces without auto-selecting |
| `Ctrl + Z` / `Ctrl + Shift + Z` (`Ctrl + Y`) | Step-by-step Undo / Redo |
| `Esc` | Keep all created islands and exit |

### Select Mode (3D Interactive Face Selection)
| Shortcut | Action |
| :--- | :--- |
| `Enter` / `U` | Create UV island from selected faces |
| `Alt + X` | Toggle Live Symmetry ON/OFF |
| `Backspace` | Remove selected faces from accepted islands & restore initial UVs |
| `Ctrl + Z` / `Ctrl + Shift + Z` (`Ctrl + Y`) | Step-by-step Undo / Redo |
| `Esc` | Keep all created islands and exit |

### UV Hover (UV Editor Canvas)
| Shortcut | Action |
| :--- | :--- |
| `W` | Stitch / weld hovered UV seam edge pair |
| `R` / `Shift + R` | Rotate hovered island `-90°` / `+90°` |
| `O` | Orient hovered island H/V |
| `M` | Minimize stretch on hovered island |
| `L` | Relax hovered island |
| `F` | Auto Follow Quads on hovered island |
| `Esc` | Exit UV Hover |

### Continuous Smart Pack & Modal Progress
| Shortcut | Action |
| :--- | :--- |
| `Enter` | Apply current best Smart Pack layout |
| `Esc` | Cancel Smart Pack / cancel active modal operation & restore UVs |

---

## License

Better UV is licensed under the **GNU General Public License v3.0 or later**. See the included `LICENSE` file for the full license text.
