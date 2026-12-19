---
name: retouch-studio
description: Photoshop-style photo retouching with free local AI. Portrait beauty (skin smoothing, blemish removal, under-eye dark circles, eye and teeth brightening, fuller lashes, glow), a natural phone beauty-filter look, a no-makeup groom look for men that keeps beards and stubble, digital makeup (lipstick with gloss, blush, highlight, eyeshadow, eyeliner, brows), object or person removal (content-aware fill), background removal, replacement or blur, AI upscaling, and Lightroom-style colour looks with .cube LUT export for CapCut and Resolve. Use whenever someone wants a photo retouched, beautified, cleaned up, cut out, recoloured or enlarged. Triggers include retouch, beautify, beauty filter, TikTok filter, smooth skin, dark circles, lashes, mascara, makeup, lipstick, men, no makeup, beard, stubble, remove person, remove object, erase, remove background, transparent PNG, blur background, upscale, enhance, colour grade, film look, LUT, rötuş, güzelleştir, güzellik filtresi, cilt, göz altı, kirpik, rimel, makyaj, ruj, erkek, makyajsız, sakal, arka planı sil, nesne sil, netleştir, büyüt, filtre, renk.
---

# Retouch Studio

Seven small scripts in `scripts/` that do the Photoshop / Lightroom jobs people ask for most.
All of them run on the CPU with free, open models; nothing is uploaded anywhere.
Answer the user in their own language.

| Script | Does |
|---|---|
| `beauty.py` | skin, blemishes, under-eye, eyes, teeth, lashes, glow, makeup (follows 478 face landmarks, every face in the photo) |
| `remove_object.py` | erase objects, people, text, wires, spots and fill naturally (LaMa) |
| `background.py` | cut-out PNG, new colour or photo behind the subject, portrait-mode blur |
| `upscale.py` | AI enlargement x2–x4 (Real-ESRGAN) |
| `color.py` | auto fix, sliders, 10 looks, apply or export `.cube` LUTs |
| `compare.py` | before/after sheet with optional zoom row, for checking and for the user |
| `setup.sh` | installs only missing packages; run once per session |

## Workflow

1. **Setup** (once per session): `bash <skill>/scripts/setup.sh`. Each model downloads on first use
   (face 4 MB, upscaler 4 MB, background 176 MB, object removal 208 MB) into `~/.cache/retouch-studio`
   and `~/.rembg`. Run scripts from the `scripts/` folder or put it on `PYTHONPATH` (they import `common.py`).
2. **Work on a copy** in the working directory; never overwrite the user's original.
   Phone photos often carry an orientation tag; the scripts apply it and save upright files with no
   tag. Make every check image with `compare.py` (or Python/PIL), not ImageMagick `convert -crop`,
   which can show a tagged original and an untagged result in different orientations.
3. **Look at the photo first** (view it). Note the size (`identify photo.jpg`), faces, existing makeup,
   freckles or beauty marks, what is distracting.
4. **Run in this order** when several jobs are asked for: remove objects → beauty → colour → background →
   upscale last (upscale first only when the photo is too small for the face tools, under ~400 px faces).
5. **Check every result before sending it.** Make `compare.py before after --zoom x,y,w,h` with the zoom
   on the eyes or the edited area and look at it. Fix and rerun if anything looks painted, edged,
   misplaced or unnatural. For beauty, `--debug` saves a mask overlay showing exactly where each effect
   landed.
6. **Deliver** the final file plus the before/after sheet. Say what was changed in one or two lines.

## Beauty and makeup — `beauty.py`

```bash
python beauty.py in.jpg --preset natural                    # default: clean-up, a little lash and glow
python beauty.py in.jpg --preset filter                     # the phone beauty-filter look, kept natural
python beauty.py in.jpg --preset groom                      # no makeup at all; beard and stubble kept
python beauty.py in.jpg --preset soft                       # light everyday makeup
python beauty.py in.jpg --preset glam                       # evening makeup, winged liner
python beauty.py in.jpg --preset bold-red                   # red lips + strong liner
python beauty.py in.jpg --preset none --mascara 0.7         # only one effect
python beauty.py in.jpg --preset filter --lips coral:0.4 --no-wing --face 0 -o out.jpg
```

Sliders (0–1): `--smooth`, `--undereye`, `--eyes`, `--teeth`, `--mascara` (fuller, longer lashes),
`--highlight` (cheekbones, nose bridge, cupid's bow, chin), `--glow` (soft dewy bloom), `--gloss` (lip shine),
`--sharpen` (crisp eyes, lashes, brows, lips); `--wing/--no-wing`; `--no-blemish` keeps spots and freckles;
`--keep-beard/--no-keep-beard` leaves beard, moustache and stubble out of smoothing and spot removal
(on in `groom`, add it to any preset).
Makeup layers take `colour:amount`, colour = a name or `#rrggbb`, or `off`:
`--lips` (own = the lips' natural colour, deeper; nude, rose, coral, red, berry, plum, pink) ·
`--blush` (peach, softpink, bronze) · `--shadow` (brown, taupe, smoky, gold, mauve, bronze) ·
`--liner` (black, darkbrown) · `--brows` (darkbrown, black).
`--face N` edits one face only (0 = largest). Output JSON lists faces found and blemishes removed.

Why it looks real (keep it that way when tuning): every layer is sheer colour that keeps the skin's own
light, shadow and texture; skin is softened but eyes, lashes, brows and lips stay crisp; lashes are
drawn as fine tapered strands that follow the lid and sweep outward; blush is swept along the cheekbone;
glow comes from the face's own highlights. If something reads as "painted", lower that layer before
lowering everything.

Taste rules — the goal is "rested and well-lit", never "filtered":
- Start at `natural`; go up only when asked. Smoothing above 0.6 starts to look plastic.
- **Men, and anyone who asks for "no makeup": use `groom`**, not `natural` (`natural` adds a little
  mascara and glow, which reads as makeup on many men). Never add lips, liner, lashes, blush, shadow,
  highlight or glow unless the person asks for that exact effect. If you can't tell whether a face
  wants makeup, ask instead of guessing. In group photos give each face the right preset with `--face`.
- Facial hair is part of the person: with any beard, moustache or stubble keep `--keep-beard` on, even
  outside `groom`; otherwise stubble dots get "cleaned" as spots and the beard turns patchy. Check the
  orange `beard` area in the `--debug` overlay covers the hair; the JSON gives `beard_pct`. When a
  beard is found (over 5 %), the whole lower face also gets only a light touch, because sparse
  stubble between the detected patches is too fine to find. Moles stay (they are not removed as spots
  unless small and round; use `--no-blemish` if the person has moles worth keeping).
- Smoothing keeps the face's light and shadow (nose, cheekbones, jaw) and only softens blotches.
  Always zoom the check on the nose and cheeks: if the nose looks flat or the face looks like a mask,
  lower `--smooth`.
- **Never change identity or body**: these tools do not reshape faces, slim, enlarge eyes or lighten
  skin tone, and you should not imitate that with other tools either. Overall skin tone is preserved;
  keep it that way.
- Freckles, moles and beauty marks are part of the person: if the face has them, use `--no-blemish`
  unless the user asks to remove them.
- If the person already wears makeup, do not paint over it: turn those layers off (`--lips off`, etc.).
  Heavy existing mascara or false lashes: `--mascara 0` or keep it under 0.3.
- Check lashes at 200–300 % zoom on both eyes: strands must start at the lash line and never cross
  into the eye or the brow. Eyes under ~30 px wide get no drawn lashes (too small to look real).
- Children: light clean-up only (`--preset none --undereye 0.4 --smooth 0.2`), never makeup.
- Group photos: check every face in the debug overlay; use `--face` to skip anyone who should stay as-is.
- Do not retouch ID or passport photos to change how someone looks.
- "No face found": the face is too small, turned too far, or covered. Crop closer, or upscale first.

## Remove objects — `remove_object.py`

```bash
python remove_object.py in.jpg --box 820,410,160,300 --debug          # x,y,width,height in pixels
python remove_object.py in.jpg --poly "100,200 180,190 190,320 95,330"
python remove_object.py in.jpg --mask mask.png                         # white = remove
```
Repeat `--box/--poly` for several things. To find coordinates, view the photo (and crops of it if needed)
and estimate; run with `--debug` and look at the red overlay before trusting the result.
Mark the object **plus its shadow and reflection**, a little generously (`--grow` adds N px).
Big holes (over ~25 % of the frame) can look soft: remove them in two smaller passes.

## Background — `background.py`

```bash
python background.py in.jpg --remove                 # transparent PNG (always .png)
python background.py in.jpg --color "#efe9e1"        # studio backdrop
python background.py in.jpg --image backdrop.jpg     # new scene (match its light and perspective)
python background.py in.jpg --blur 0.6               # portrait-mode lens blur, 0-1
python background.py in.jpg --mask-only              # subject mask, for other tools
```
Model picks itself (people → `u2net_human_seg`, otherwise `isnet-general-use`); for products and objects
pass `--model isnet-general-use`; `birefnet-portrait` gives the finest hair but is ~900 MB and slow.
Zoom into hair and shoulders when checking edges.

## Upscale — `upscale.py`

```bash
python upscale.py in.jpg                    # 4x
python upscale.py in.jpg --scale 2
python upscale.py face.jpg --mix 0.7        # portraits: keeps skin from looking painted
```
About 40 s per input megapixel. Over 1.5 MP it stops unless `--force`; crop first when only part matters.
Real-ESRGAN invents plausible detail: say so if the user needs forensic accuracy.

## Colour — `color.py`

```bash
python color.py in.jpg --auto                                   # gentle auto fix
python color.py in.jpg --look warm-film --strength 0.7 --grain 0.25
python color.py in.jpg --exposure 0.3 --shadows 25 --highlights -20 --vibrance 15 --temp 8
python color.py in.jpg --lut film.cube
python color.py --look teal-orange --export-cube teal-orange.cube   # LUT for CapCut / Resolve / Premiere
python color.py --list-looks
```
Looks: warm-film, portrait-film, golden-hour, teal-orange, cool-cinema, moody, matte, vivid, bw-classic, bw-soft.
Sliders −100..100: contrast, highlights, shadows, whites, blacks, saturation, vibrance, temp, tint, clarity,
fade; exposure in EV; vignette, grain, sharpen 0..1. `--export-cube` bakes everything except clarity,
sharpen, vignette and grain (those are not colour) so a photo and a video can share one look.
`--auto` balances white from neutral areas only, so a green park or a red wall will not tint skin.

## Output

JPEG at quality 95 with 4:4:4 chroma, PNG for transparency; EXIF rotation applied, colour profile kept.
For Instagram, finish with a 4:5 crop at 1080×1350 (or 2160×2700) after all edits.

## Credits

Code: retouch-studio by Ayşe İpek, MIT licence. Models are downloaded from their publishers at run time and keep their own
licences: MediaPipe Face Landmarker (Google, Apache-2.0), LaMa inpainting (Apache-2.0; ONNX port by
Carve), Real-ESRGAN general-x4v3 (BSD-3-Clause), rembg (MIT) with U²-Net / IS-Net models.
