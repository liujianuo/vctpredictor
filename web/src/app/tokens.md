# P9 — Design tokens and primitives

This file is the authoritative §9 cross-reference for the design-token
surface. It documents, per §9 failure mode and per §9 constraint: what
fails, which token/rule avoids it, and which `tokens.test.ts` assertion
guards it. Read it together with `tokens.css` (the source of truth) and
`tokens.test.ts` (the regression guard).

Reference points:

- Tokens: `tokens.css` — raw `--vct-*` custom properties (light `:root` +
  dark `prefers-color-scheme` palettes), an `@theme inline` block
  re-exposing them to Tailwind utilities, and the `.vct-side-*` /
  `.vct-segment-*` primitive classes.
- Globals: `globals.css` — imports `tokens.css`, points `body` at the
  semantic tokens, and holds the `:focus-visible` and
  `prefers-reduced-motion` rules.
- Guard: `tokens.test.ts` — non-DOM Vitest reading both CSS files as text
  (no jsdom), asserting token-group presence, primitive-class presence,
  the two-channel overtime declarations, the global rules, the dark
  palette block, and one deliberately narrow *absence* check (below).

---

## Palette — §9 failure: cream-and-terracotta palettes

**(a) Failure mode.** §9: "avoid the generated-page defaults: cream-and-
terracotta palettes." Cream/terracotta (and its close relatives — warm
beige backgrounds, orange-brown accents) reads as marketing/broadcast
graphics, the wrong vernacular for statistical reporting.

**(b) Avoiding tokens.** The semantic palette register is *cool neutral
slate grays plus a restrained hue pair for data channels and one deep
ink-navy accent* — styled after statistical-report tables and plots, not
marketing gradients:

- `--vct-color-surface` / `--vct-color-surface-raised` — cool near-white
  (slate) in light, slate-900/800 in dark; never a warm off-white.
- `--vct-color-text` / `--vct-color-text-muted` / `--vct-color-border`.
- `--vct-color-accent` — a deep ink-navy, **spent by the ranked veto
  list** (P13a's `RankedVetoRow`; P13b extends the same element, the "one
  bold element" §9 principle). It is applied to exactly one restrained
  thing inside a row: the flip-favourite indicator ("Flips the favourite —
  «team» favoured"), which only appears when that veto's `favorite_flips`
  is true. The rank and the other row fields deliberately do NOT consume
  it; spreading the accent across generic chrome would violate the
  principle, and REVIEW should flag it if it ever appears elsewhere.
- Both palettes are fully declared: every theme-dependent colour has a
  light value at `:root` and a dark value under
  `@media (prefers-color-scheme: dark)` — there is no
  "light-only + grayscale" shortcut.

**(c) Test pointer.** `tokens.test.ts` — the semantic palette group test
(deletes-wholesale guard) and the dark-palette test (each semantic token
must be declared at least twice across the file — once per theme — so a
light-only regression fails).

---

## Eyebrow labels — §9 failure: all-caps eyebrow labels above every heading

**(a) Failure mode.** §9: avoid "all-caps eyebrow labels above every
heading" — the dashboard-template pattern of a tiny uppercase
letter-spaced label over each block heading.

**(b) Avoiding tokens/rules.** This is a **deliberate omission**, not an
oversight: no eyebrow-label token exists in `tokens.css` (the type scale
stops at five quiet steps, `xs…xl`, with no display/eyebrow step), and no
`text-transform: uppercase` rule is attached to any heading or
eyebrow-class selector in either `tokens.css` or `globals.css`. Heading
hierarchy is carried by the type-scale tokens and weight
(`--vct-font-weight-normal/medium/semibold`) only.

**(c) Test pointer.** `tokens.test.ts` — the negative assertion: no
selector containing `eyebrow` exists in either CSS file, and no
`text-transform: uppercase` declaration appears in either. The check is
scoped to exactly these two files so legitimate uppercase use elsewhere
(icons, badges in later milestones) is not forbidden.

---

## Identical rounded cards — §9 failure: identical rounded cards for dissimilar content

**(a) Failure mode.** §9: "Ten items is a scannable list, not ten cards.
… Identical rounded cards stacked ten deep is the failure mode to avoid."

**(b) Avoiding tokens/rules.** A **forward-looking convention for P10+
consumers**: `tokens.css` intentionally does not define one generic
`.card` class (or any component class at all — components are P10+/P11+
territory). What exists instead is the raw material for differentiated
layout: the spacing scale (`--vct-space-1…8`), `--vct-color-border`,
`--vct-color-surface-raised`, and the surface/text tokens. A single
reusable card shape does not exist, so later milestones are not tempted
to reach for one; the ranked list (P13a) should consume rows of that
raw material, not ten rounded cards.

**(c) Test pointer.** No automated absence assertion — the guard is
structural: `tokens.css` contains no element/component selector other
than the four `.vct-*` primitives, and the token-group tests ensure the
spacing/border raw materials exist for P10+ consumers. REVIEW checks the
"no `.card`" convention by reading this doc and `tokens.css`.

---

## Fade-and-slide-up — §9 failure: fade-and-slide-up on every section

**(a) Failure mode.** §9: avoid "fade-and-slide-up on every section" —
the template habit of animating each section into view on scroll.

**(b) Avoiding tokens/rules.** Two layers. First, a convention: no
entrance-animation utility class or animation token is defined anywhere
in this milestone — motion tokens exist only for small transitions
(`--vct-motion-duration-fast` = 100ms, `--vct-motion-duration-base` =
200ms), not for scroll-triggered entrances. Second, a hard rule in
`globals.css`: `@media (prefers-reduced-motion: reduce)` collapses every
`transition-duration` / `animation-duration` to ~0.01ms and forces
`scroll-behavior: auto`, so even transitions P10+ adds later are
suppressed for users who ask.

**(c) Test pointer.** `tokens.test.ts` — the `prefers-reduced-motion`
media-query test (block exists in `globals.css`) and the motion-token
group test. The "no entrance utility" half is convention-only; the
reduced-motion rule is the enforceable backstop.

---

## Numbered markers — §9 failure: numbered markers on things that are not sequences

**(a) Failure mode.** §9: avoid "numbered markers on things that are not
sequences." Numbering is justified for the veto sequence — seven ordered
steps with alternating actors (§9: "The veto sequence is genuinely a
sequence") — and nowhere else: not the ranked list (a ranking), not the
scoreline bars (a distribution). P13a's `RankedVetoRow` renders `veto.rank`
as a plain labelled data field (`Rank 3`), which is the ranking's own value
rather than a sequential marker; no `.vct-step` / counter / numbered-list
primitive was introduced.

**(b) Avoiding tokens/rules.** Convention at this milestone: no
`.vct-step` / counter / ordered-list primitive is defined, and no
numbering utility is promoted. Only the veto sequence earns numbering,
and that sequence is P13a/P13b territory — out of scope for P9. When P13
arrives, numbering should be expressed as a deliberate, single-purpose
primitive (or SVG annotation), not a generic utility.

**(c) Test pointer.** No automated assertion — the guard is the absence of
any step/counter class in `tokens.css` plus this documented convention;
REVIEW checks it. (Contrast with the eyebrow negative assertion, which is
automated because §9 names the *pattern* as the risk; a step-counter
utility would be a new invention here, and there is no such class to
slip in unnoticed.)

---

## Dual-channel encodings — §9: colour must not be the sole carrier

§9 requires a second channel for both the A/B distinction and the
regulation/overtime distinction. Each encoding is expressed as a
**convention plus minimal utility classes** (not components) so it is
greppable and testable before any screen consumes it.

### A/B: colour + position + label

- Colour channel: `--vct-color-team-a` / `--vct-color-team-b`, consumed
  by `.vct-side-a` / `.vct-side-b` (each sets `color` only).
- Position channel (structural, not a token): team A is always
  left/first in DOM order and in any row layout; team B is always
  right/second. **Never swapped based on who is favoured.**
- Label channel (required at point of use): a visible text label —
  `"A"`, `"B"`, or the team display name — must sit adjacent to any use
  of the classes.

Explicit rule: **do not ship `.vct-side-a` / `.vct-side-b` without an
adjacent text label; colour + class name alone is exactly the
single-channel failure mode this encoding exists to prevent.**

### Regulation/overtime: colour + texture + label

- Colour channel: `--vct-color-regulation` / `--vct-color-overtime`.
- Texture channel: `.vct-segment-overtime` declares **both**
  `background-color: var(--vct-color-overtime)` **and**
  `background-image: var(--vct-texture-overtime)` — the texture (a small
  repeating-linear-gradient hatch, defined inline in `tokens.css` so it
  needs no asset pipeline) is present in the CSS itself, not just
  documented. Regulation segments are flat: `.vct-segment-regulation`
  declares colour only, so the hatch is what distinguishes overtime at a
  glance in print/grayscale/colour-blind conditions.
- Label channel (required at point of use): a text label such as `"OT"`
  is still required wherever the class is used — texture supplies the
  second channel for anyone not visually parsing texture at all.

Note for P10 (composition resolved at P10 build time, per the P10 plan's
open call): the four-way distribution bar (A-regulation / A-OT / B-OT /
B-regulation) composes these encodings as **A/B → colour channel** (the
`--vct-color-team-a`/`-b` tokens as SVG fills) and **regulation/overtime →
texture channel** (flat vs the hatch) — deliberately NOT colour →
regulation/overtime with A/B left to position: the two OT segments are
adjacent, so a shared amber+hatch treatment would erase the A-OT | B-OT
boundary and collapse the bar to three readable states, failing §7.2's
"four distinguishable states" requirement.

Because `background-image` is a CSS box-model property that does not
render on SVG shape elements, the chart primitives do NOT reuse
`.vct-segment-overtime`; the SVG-native counterpart of
`--vct-texture-overtime` — same 135° angle, same
surface-raised-at-55%-opacity stripe formula, painted as a `<pattern>`
whose id is `useId()`-scoped per component instance — lives in
`components/charts/svgSupport.tsx` (`OvertimeHatchPattern`), so the CSS
texture is not orphaned by its absence from `.tsx` files. Consequence of
the composition: the charts consume the A/B tokens and the hatch but not
the amber `--vct-color-overtime` token, which remains the HTML-side
overtime colour for non-chart consumers — both stay single-source in
`tokens.css`.

**(c) Test pointers.** `tokens.test.ts` — the primitive-class presence
test (all four selectors) and the two-channel overtime test (the colour
declaration and the `background-image` texture declaration are asserted
as two independent matches, so deleting either one fails).

---

## Focus visibility — §9 constraint

Visible keyboard focus is provided by the `:focus-visible` rule in
`globals.css`, consuming `--vct-focus-ring-color` /
`--vct-focus-ring-width` from `tokens.css` (an outline, not a removal —
the indicator stays visible for keyboard users). Per-component focus
styling from P10+ should extend this rule, not replace it.

**Test pointer.** `tokens.test.ts` — the `:focus-visible` test (rule
exists in `globals.css` and references the focus-ring token) plus the
focus-ring token-group test.

---

## Reduced motion — §9 constraint

See "Fade-and-slide-up" above: the `prefers-reduced-motion` block in
`globals.css` is the enforceable rule; the motion-duration tokens
(`--vct-motion-duration-fast` = 100ms, `--vct-motion-duration-base` =
200ms) are the design's default durations for P10+ transitions.

**Test pointer.** `tokens.test.ts` — the `prefers-reduced-motion`
media-query test.

---

## Intentional non-tokens (checklist for REVIEW)

| Not defined here | Why (per §9 / roadmap) |
| --- | --- |
| No eyebrow-label token, no uppercase heading rule | All-caps eyebrow labels are a named failure mode; the omission is deliberate and tested. |
| No generic `.card` class | Identical rounded cards are a named failure mode; spacing/border tokens are the raw material instead (P10+ convention). |
| No entrance-animation utility | Fade-and-slide-up is a named failure mode; the reduced-motion rule is the backstop. |
| No step/counter/ordered-list primitive | Numbering is justified only for the veto sequence; P13a renders `veto.rank` as a labelled data field, not a numbered marker. |
| No typeface decision | Geist stays wired (per plan); judging the typeface register is out of scope for a token-plumbing milestone. |
| No `/tokens` preview route | Out of scope for an S milestone (per plan resolved question 7); CSS + doc + test are the reviewable surface. |
