# Rupokar | Image Prompting Guide
**Kalponic Studio · v0.1.0 release companion · 14 December 2026**

Create more. Upgrade less.

## 1. Choose the right model
Rupokar is a curated local media engine, not an all-model launcher. Start with the checkpoint and recipe that match the work, not the largest model you can download. The five image families below have generated successful images in our ComfyUI qualification suite. That does not imply every quantization, backend, editing feature or resolution has passed the native/host Rupokar gate.

| Model / variant | Best use | Local starting point | Status |
|---|---|---|---|
| Anima Base Q6_K | Anime, cartoons, game illustrations | 768², 30 steps, CFG 4 | Preferred illustration checkpoint |
| FLUX.2 Klein Base 4B | Assets, composition, photo edits | 768², 20 steps, CFG 4 | Q5 recipe; Ojon Q4 promising, engine/edit parity pending |
| Z-Image Turbo W4A8 | Realistic portraits, products, interiors | 768², 8 steps, CFG 1 | Preferred fast photographic candidate |
| Krea 2 Turbo Q5_K_M / NVFP4 | Art direction, editorial, visual exploration | 768², 8 steps, CFG 1 | Q5 quality reference; NVFP4 faster alternative |
| MiniMax H3 Image Ojon Q5 / W4A8 | Complex scenes, posters, production sheets | 2048² first quality retest, 6 steps | Higher-memory option; low-memory and 4 MP+ qualification pending |

The settings are starting points, not universal recommendations. Use the supplied recipe for the actual backend. A CFG value in one runtime does not necessarily mean the same thing in another. In particular, no-guidance Turbo models typically use CFG 1 in ComfyUI and guidance_scale 0 in upstream APIs. Do not force a single sampler, text encoder, VAE or step count onto every family.

## 2. Five rules for better images
1. Describe a concrete result: who or what, what is happening, where, how the image is framed, and its medium or style.
2. Put essential requirements first. Resolve contradictory instructions. Describe what should appear rather than relying on a long list of unwanted things.
3. Choose canvas shape and size separately in the recipe. Portrait for a full standing character, landscape for a room, square for a product or icon. Allow enough pixels for the important face, text or object.
4. For editing, say what changes and what stays. Attach reference images through the actual workflow; mentioning a file name does not load it. Label reference order clearly.
5. Iterate with a fixed seed and one change at a time. Compare another seed before declaring a model defective. Save the actual expanded prompt, settings and output.

A useful generic brief: **deliverable → subject/action → arrangement → setting → style/materials → light/color → specific constraints**. For simple ideas, a few precise sentences suffice. For complex designs, describe individual regions and relationships. Do not add luxury, glamour or expensive surroundings unless requested.

## 3. Anima Base — illustration and stylized art
Anima is a compact 2B text-to-image model for non-photographic artwork. Base is flexible and responds to both anime-style tags and prose. Aesthetic is a separate fine-tune; Turbo is distilled. These are not interchangeable checkpoints.

**Prompt recipe:** a short quality/safety tag prefix, then subject count and visual characteristics, then a natural-language sentence for composition and mood. Use lowercase tags with spaces; score tags keep underscores. Start Base at 30–50 steps, CFG 4–5; ER-SDE is a useful upstream default if available, Euler is a locally tested starting point. Try 768–1024 px first; upstream documents a broader 512²–1536² area range. Use negative conditioning on Base, avoiding overstuffed negatives. Do not copy the Base score-tag recipe into Aesthetic/Turbo blindly.

Example A — children's cartoon (positive):
```
masterpiece, best quality, score_7, safe, animal character, fox, apron, bakery, warm colors,
A cheerful little fox baker carries a tray containing exactly three round buns. Full-body view, readable silhouette, soft painted animation background, clean curved linework, warm morning light, simple shelves behind him.
```
Example B — RPG character:
```
masterpiece, best quality, score_7, safe, 1girl, solo, full body, armor, blue cape, standing,
An adult knight stands on a stone path holding a sheathed sword at her side. Practical silver armor, weathered boots, blue cloth cape, clearly separated hands and limbs, restrained heroic pose, clean anime shading.
```
Example C — background:
```
best quality, safe, scenery, mountain village, river, bridge, morning,
Hand-painted animated film background, small timber houses beside a winding river, flowering trees, a stone bridge leading into the village, cool distant mountains, warm sunlight, clear foreground and background layers.
```
Suggested Base negative (original shortened recipe):
```
low quality, score_2, blurry, jpeg artifacts, extra fingers, malformed hands, distorted anatomy
```
If over-sharpened or cluttered, reduce CFG or remove score tags before blaming compression. Anima is not the first choice for realistic photography or long typography. Local result: owner preferred Q6 over the tested mixed W4A8 across four subjects; improved prompts can be retested, but Q6 remains the reference.

## 4. FLUX.2 Klein Base 4B — general generation and editing
Our curated checkpoint is the **undistilled Base** variant, not the four-step Klein. It supports general image creation and reference editing in the upstream model. Local generation was tested with 20 steps, CFG 4 and Euler; the upstream Base examples also use longer 50-step runs. Increase steps for a controlled quality retest rather than assuming the fast distilled recipe applies. Use clear natural language and specify exact object relationships. Avoid treating negative prompts as the main steering method.

Example A — game asset:
```
A weathered medieval brass compass viewed from a three-quarter front angle against a plain gray background. A hinged cover, readable compass needle, aged brass, engraved markings, tiny scratches and realistic metal reflections. The complete object is visible with even neutral lighting, suitable as a game asset modeling reference.
```
Example B — composition:
```
A studio photograph on a pale wooden tabletop, exactly three objects: a red ceramic mug on the left, a blue glass bottle in the center, and a yellow wooden cube on the right. All three objects are separated and fully visible. Eye-level camera, soft daylight and natural contact shadows.
```
Example C — reference editing (attach the source image):
```
Change the leather bag to dark green canvas. Preserve the original silhouette, proportions, buckles, stitching layout, camera angle, background and lighting. Only the material and color of the main bag panels change.
```
Example D — typography:
```
A two-color vintage travel poster of a coastal village at dusk. A large clean headline at the top reads exactly "COASTAL ESCAPE". No other lettering. Flat teal and warm orange shapes, clear visual hierarchy, generous margins.
```
For multiple references, say which supplies identity, garment or setting and which features to keep. Upstream support is not a promise that every local recipe supports multi-reference input; use the documented workflow. The local Q4 candidate is smaller and owner-approved for text-to-image; compare edits against Q5 before promoting or retiring Q5. Check exact text manually.

## 5. Z-Image Turbo — fast photography
A distilled image model particularly useful for realistic people, objects and places. Write the intended photograph in complete natural language. Describe pose, framing, materials, lighting and depth rather than accumulating generic quality adjectives. Optional prompt expansion is supported upstream; review the expanded prompt. The Turbo model uses no conventional classifier-free guidance; the upstream Diffusers example uses 9 scheduler steps for 8 denoiser forwards, our ComfyUI baseline uses 8 steps and CFG 1. Negative prompts are unnecessary in this mode.

Example A — documentary portrait:
```
A documentary photograph of an adult woman in her thirties sitting beside a window in an ordinary home. Dark hair loosely tied back, simple cotton shirt, natural matte skin and subtle expression. Eye-level medium close-up with a 50mm lens, soft overcast daylight from the left, restrained natural color, background softly out of focus.
```
Example B — product:
```
A close product photograph of an analog wristwatch on a dark slate surface. Brushed steel case, fine dial markings, realistic glass reflections, leather strap lying naturally, one soft rectangular light above and a subtle edge light. Sharp watch details, believable contact shadow, clean background.
```
Example C — environment:
```
An ordinary neighborhood cafe on a rainy evening, dark wooden tables, warm pendant lamps, rain streaking down large street-facing windows, reflected amber light on wet pavement. Wide interior composition, realistic materials, no crowds, quiet and lived-in rather than luxurious.
```
Start 768² or 1024² if memory allows. If the result looks waxy, specify natural skin/materials and believable light; change seed. Z-Image Turbo is not the same as Z-Image Base or Edit. The four W4A8 images passed the owner's initial visual review; no new quant is necessary for this release candidate.

## 6. Krea 2 Turbo — art direction and visual exploration
Krea 2 is an image model oriented toward aesthetic exploration; Turbo is an eight-step distilled checkpoint. Use prose describing the medium, layout, palette, texture, lighting and mood. The developer's guide uses detailed descriptions and 2K examples; short prompts can also work. Enclose desired visible words in quotation marks. Begin with 768² for lower-memory workflows, then compare 1024² and 2048² on suitable hardware. Do not claim 2K is qualified on a 4 GB GPU without evidence.

Example A — fantasy environment:
```
Painterly fantasy game environment showing a ruined stone village in a forested valley. A broken archway frames the foreground, moss-covered stairs lead toward weathered houses, and distant mountains fade into blue haze. Amber afternoon light, earthy colors, visible brush texture, layered depth and visual storytelling.
```
Example B — graphic poster:
```
Mid-century screen-printed science museum poster. Central geometric silhouette of a radio telescope angled toward a starry sky, two-color navy and ochre palette, slightly grainy ink on paper, generous margins. The headline reads exactly "NIGHT SIGNALS". No additional text.
```
Example C — editorial photography:
```
A candid editorial photograph of a woodworker at a practical workbench, wearing a plain work shirt and carefully holding a carved wooden object. Dusty window light, believable hands, warm neutral palette, subtle analog grain, quiet concentration. The workshop is modest and functional.
```
Use the Q5_K_M recipe as the quality reference, NVFP4 as a provisional faster option. Keep its matching text encoder and VAE; formats and devices may differ. Our four 768² images per version are not sufficient to establish best-quality 2K behavior.

## 7. MiniMax H3 Image — high-resolution production work
H3 Image is distinct from H3 Video. It is a high-resolution multimodal image generator/editor with upstream support for up to 16 reference images. The original developer describes an effective area of roughly 4–20 megapixels and a preferred area near 16 MP, typically six sampling steps. A 1024² test is about 1 MP and is therefore not an adequate measure of the intended quality ceiling. Our initial local H3 tests used a Molmo encoder and compressed denoisers; encoder, quantization and runtime differences may contribute to quality.

| Canvas | 4 MP local quality retest | Approx. 16 MP upstream-style target |
|---|---:|---:|
| Square | 2048 × 2048 | 4096 × 4096 |
| 4:3 | 2368 × 1760 | 4736 × 3552 |
| 16:9 | 2720 × 1536 | 5472 × 3072 |
| 3:4 | 1760 × 2368 | 3552 × 4736 |

These are illustrative aligned dimensions, not guarantees of backend fit. Keep dimensions divisible by the actual workflow requirements. Use tiled decoding if supported; a larger denoising canvas also increases compute/memory. Start with 4 MP on a suitably equipped machine, then 16 MP if resources allow. Do not advertise these sizes under 4 GB yet.

**Prompt recipe:** define purpose and deliverable, canvas/aspect, overall composition, each subject and action, spatial layout, visual style, materials, light and exact wording. For editing, identify references in the actual API's convention and specify preserved properties. Local serving does not necessarily replicate the hosted prompt-expansion stage; write a complete prompt explicitly. Use 6 steps and the matching recipe's no-guidance setting.

Example A — cinematic reference still, landscape:
```
Create a realistic live-action production still for a short film about a freelance digital artist working with an older laptop. Landscape composition, eye-level three-quarter view with a 35mm photographic perspective. An adult woman in her early thirties sits at a modest wooden desk, her face clearly visible in the middle ground. She wears a charcoal cotton sweater and ordinary trousers, with natural dark hair and minimal makeup. Her expression is quietly disappointed as she studies previous artwork on her laptop. A basic drawing tablet, notebook and a few printed illustrations rest on the desk, with a plain wall and affordable furniture behind her. Soft window daylight and a modest desk lamp, believable hands and fabric folds, natural matte skin, restrained color grading. No luxury decor or graphic overlays.
```
Example B — game character production sheet:
```
Create a high-resolution landscape character modeling reference sheet for an adult fantasy engineer. Three orthographic full-body views arranged left to right: front, side and rear, all the same scale and identical clothing. A separate close-up of the face in the upper-right area shows natural proportions, dark hair and a focused expression. Practical brown leather work coat, tool belt, plain trousers and sturdy boots. Show garment seams, fasteners and clear joint silhouettes. Neutral light gray backdrop, even soft illumination, no perspective distortion in the turnaround views. Keep the character fully visible and each view clearly separated. No labels or decorative text.
```
Example C — advertising, square:
```
Create a premium product photograph of a small amber glass perfume bottle centered on a dark stone pedestal. The bottle occupies the central half of the image; precise reflections reveal its glass thickness and a matte black cap. Behind it, a subtle warm-to-charcoal gradient with soft edge lighting. Its cream paper label reads exactly "AMBER" in clean black uppercase letters. No additional text or logos. Clear typography, realistic materials, controlled highlights, generous negative space.
```
Example D — reference edit:
```
Use the first attached image as the character identity and the second as the room reference. Place the same adult character seated at the desk in that room, looking toward the laptop. Preserve the first image's face, hair and clothing and the second image's furniture arrangement and lighting. Change only the pose and framing as necessary. Keep facial details visible and hands resting naturally on the desk.
```
Do not assume face degradation is quantization alone. Test the same seed/prompt at 1024² and 2048² with the same Q5/encoder first; then compare Q5 vs W4A8 at 2048²; only after that compare encoders and higher areas. Model-specific prompt improvements must be held constant when comparing quantizations. For small faces, crop closer or allocate more canvas pixels rather than requesting excessive tiny detail.

## 8. Troubleshooting and practical workflow
| Symptom | Try first |
|---|---|
| Wrong number of objects | State exact number and separate positions; simplify composition |
| Wrong or extra text | Quote exact words, reserve space, use fewer words; inspect manually |
| Strange hands | Specify simple pose, visible separated hands, give hands adequate pixels |
| Identity drift in edits | Attach consistent reference; explicitly preserve identity and lighting |
| Plastic skin | Natural texture, ordinary light, restrained retouching; change seed |
| Anima clutter | Lower CFG or remove quality/score tags; keep the negative short |
| H3 small-face weakness | Increase canvas area or use closer framing, then compare |
| Out of memory | Check free VRAM/RAM with doctor; use supported smaller recipe, resolution or CPU offload where available |
| Slow first image | Model loading is part of cold run; batch prompts by checkpoint for warm reuse |

Generate → inspect → optional targeted edit/refinement → upscale only if needed → export. Keep original images and avoid changing a good face automatically. ComfyUI can host external refinement workflows; do not imply every third-party upscaler is part of Rupokar's engine. Probaho project reference packs and automatic prompt profiles are planned UX, not a requirement for using this guide.

## 9. Reproducible local tests
The initial image suite generated 36 images in ComfyUI with seed 42. Four distinct subjects per checkpoint; 768² except H3 at 1024². All completed, but successful execution is not visual parity or hardware-cap proof. Initial owner preferences: Anima Q6 over mixed W4A8, FLUX Q4 promising, Z-Image W4A8 satisfactory, Krea Q5 quality reference with usable NVFP4, H3 larger-canvas retest needed. Do not treat these observations as universal rankings. The examples in this guide are new suggested prompts, not a claim that every example has been rendered.

For an A/B test, record checkpoint/hash, encoder, VAE, recipe, backend, GPU/free memory, resolution, seed, sampler, schedule, steps, CFG, positive/negative prompt, reference IDs, cold/warm time, measured dedicated/shared VRAM/RAM and output hash. Score composition, prompt adherence, anatomy, text, texture and model-specific use case. For edits check both requested change and preservation. Repeat across seeds. Do not delete the reference model until the smaller candidate passes the relevant ComfyUI and Rupokar workflows. Distinguish configured memory budget from measured device peak.

## 10. Primary reading and model references
Accessed 14 December 2026. This guide paraphrases model-developer guidance and adds original Kalponic Studio examples and conservative local starting settings.

- CircleStone Labs, Anima model card and generation/prompt settings: https://huggingface.co/circlestone-labs/Anima
- Black Forest Labs, FLUX.2 Klein Base 4B card: https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
- Black Forest Labs, FLUX image best practices: https://github.com/black-forest-labs/skills/tree/master/skills/flux-image-best-practices
- Tongyi-MAI, Z-Image project: https://github.com/Tongyi-MAI/Z-Image
- Tongyi-MAI, developer prompting guidance: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/discussions/8
- Krea, Krea 2 repository and prompt guide: https://github.com/krea-ai/krea-2 and https://github.com/krea-ai/krea-2/blob/main/docs/prompting.md
- MiniMax, H3 Image model card and local deployment: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image and https://github.com/MiniMax-AI/MiniMax-H3-Image
- MiniMax, H3 Image prompt writing skill: https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/SKILL.md

**Rupokar — Create more. Upgrade less.**
