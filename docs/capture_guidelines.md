# Phone Capture Guidelines — Ìran-Àyè

Good input footage is the single largest factor in 3D Gaussian Splatting and metric room accuracy. Follow this 60-second checklist on any modern **Android** or **iPhone** camera.

---

## Camera Settings

- **Resolution & FPS:** `1080p` or `4K` at **30 fps** (avoid 60 fps in dim interiors—it halves shutter exposure time and increases noise).
- **Lens:** Use the **1× main wide lens** (or `0.5×` ultra-wide *only* in very tight bathrooms/hallways). **Never zoom in/out** mid-recording—fixed focal length keeps SfM bundle adjustment stable.
- **Orientation:** **Landscape (horizontal)** preferred for wider wall overlap, held steadily without rotating between portrait and landscape mid-clip.
- **Exposure / Focus Lock:** Tap-and-hold on a mid-lit wall to lock AE/AF if your camera app supports it (reduces brightness jumps when passing bright windows).

---

## Walking Pattern (45–90 seconds)

1. **Perimeter Loop (Eye Level, ~1.5 m):** Walk slowly along the perimeter pointing inward toward the opposite wall and floor/ceiling junctions. Keep at least **60–70% visual overlap** between steps.
2. **Slow Pans at Corners:** Avoid whipping the camera across blank white corners. Instead, *step laterally* (parallax translation) while panning gently.
3. **Second Pass (Low / High Angle):** Do one quick pass angled slightly downward (~30°) to capture furniture undersides and floor edges cleanly.
4. **Close the Loop:** End your walk back near your starting viewpoint so `NetVLAD` + `LightGlue` loop closure locks the room geometry with zero drift.

---

## Lighting & Scene Prep

- Turn on all interior lights and draw sheer curtains over harsh direct sunlight if windows blow out to pure white.
- Keep people, pets, ceiling fans, and TV screens still/off during capture—moving objects create floating splat artifacts.
- **Optional 1-Click Metric Calibration Reference:** Note one easily visible length in the room (e.g., standard door height `2.10 m`, desk width `1.40 m`, or place a sheet of A4 paper `0.297 m` on the table) to refine automatic `UniDepth v2` scale from ~4% error down to **< 1.5%**.
