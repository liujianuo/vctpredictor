# Design tokens and primitives

This file is the authoritative design-token cross-reference. It documents,
per §9 failure mode and per §9 constraint: what fails, which token/rule
avoids it, and which `tokens.test.ts` / `contrast.test.ts` assertion guards
it. Read it together with `tokens.css` (the source of truth) and the tests
(the regression guards).

Reference points:

- Tokens: `tokens.css` — raw `--vct-*` custom properties (light `:root` +
  dark `prefers-color-scheme` palettes), an `@theme inline` block
  re-exposing them to Tailwind utilities, the `.vct-segment-*` primitives
  and the section-3b team-colour plumbing (`--vct-team-*` properties,
  `.vct-team-scope`, `.vct-team-mark`, `.vct-team-swatch`, `.vct-swatch-*`).
- Globals: `globals.css` — imports `tokens.css`, points `body` at the
  semantic tokens, and holds the `:focus-visible` and
  `prefers-reduced-motion` rules.
- Guards:
  - `tokens.test.ts` — non-DOM Vitest reading both CSS files as text (no
    jsdom), asserting token-group presence, primitive-class presence, the
    two-channel overtime declarations, the team plumbing rules and their
    dark-mode re-declarations, no text-colour use of team properties, the
    global rules, the dark palette block, and narrow *absence* checks.
  - `contrast.test.ts` — WCAG contrast ratios computed from `tokens.css`
    for both palettes, the grayscale guard (every hex is R = G = B), the
    surface envelope, the focus ring, and the shipped contract team
    colours against both surfaces.
  - `no-hardcoded-colour.test.ts` — fails on hex/rgb/hsl/oklch literals,
    Tailwind palette utilities, removed token/class names, or team
    variables used as text colour in `web/src` TS/TSX.

---

## Palette — §9 failure: cream-and-terracotta palettes

**(a) Failure mode.** §9: "avoid the generated-page defaults: cream-and-
terracotta palettes." Cream/terracotta (and its close relatives — warm
beige backgrounds, orange-brown accents) reads as marketing/broadcast
graphics, the wrong vernacular for statistical reporting.

**(b) Avoiding tokens.** The palette is a **neutral monochrome grayscale
register** — equal R = G = B values only — styled after statistical-report
tables and plots. **The only hue on the site is team colour**, which comes
from the contract v5 `Team.color.light` / `Team.color.dark` fields per
fixture/result record and reaches the DOM through CSS custom properties
(section 3b), never as a hard-coded value in the frontend:

- `--vct-color-surface` / `--vct-color-surface-raised` — near-white grays
  in light, near-black grays in dark.
- `--vct-color-text` / `--vct-color-text-muted` / `--vct-color-border`.
- `--vct-color-accent` — max-contrast strong ink (black in light, white in
  dark), **spent by the ranked veto list** (P13a's `RankedVetoRow`; P13b
  extends the same element, the "one bold element" §9 principle). It is
  applied to exactly one restrained thing inside a row: the flip-favourite
  indicator ("Flips the favourite — «team» favoured"), which only appears
  when that veto's `favorite_flips` is true. The rank and the other row
  fields deliberately do NOT consume it; spreading the accent across
  generic chrome would violate the principle, and REVIEW should flag it if
  it ever appears elsewhere.
- `--vct-color-regulation` / `--vct-color-overtime` — gray mark colours;
  overtime pairs its gray with the hatch texture.
- `--vct-color-team-neutral` — the neutral fallback (`#7a7a7a`, equal to
  the Python `NEUTRAL_BASE`) for a record whose `color` is null, and the
  default before any team scope is applied.
- `--vct-logo-plate` — transparent in light, a light gray plate in dark,
  behind VLR logo thumbnails so dark artwork stays legible on the dark
  surface (no CSS filters/inversion; monogram fallbacks do not use it).

**Surface envelope.** The shipped team colours are clamped by the export
against a fixed contrast envelope: `color.light` clears 3:1 against any
surface at least as light as `#f2f2f2`, and `color.dark` clears 3:1
against any surface at most as light as `#2a2a2a`. The theme's surfaces
therefore respect that envelope — light `surface` / `surface-raised`
have relative luminance at least `#f2f2f2`'s, dark ones at most
`#2a2a2a`'s. `contrast.test.ts` enforces both the envelope and the
shipped-colour contrast.

Both palettes are fully declared: every theme-dependent colour has a
light value at `:root` and a dark value under
`@media (prefers-color-scheme: dark)` — there is no "light-only" shortcut.
Theme switching is `prefers-color-scheme` only (no toggle).

**(c) Test pointer.** `tokens.test.ts` — the semantic palette group test
(deletes-wholesale guard) and the dark-palette test (each theme-dependent
token must be declared at least twice across the file). `contrast.test.ts`
— text tokens ≥ 4.5:1, mark tokens (team-neutral, regulation, overtime)
≥ 3:1, grayscale guard, surface envelope, focus ring ≥ 3:1, and every
shipped team colour ≥ 3:1 against both surfaces of its theme (and against
the in-segment label halo, which is the surface colour).
`no-hardcoded-colour.test.ts` — no colour literals
or palette utilities in `web/src` TS/TSX.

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
than the `.vct-*` primitives, and the token-group tests ensure the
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
**convention plus minimal utility classes / plumbing** so it is
greppable and testable.

### A/B: team colour + position + label

- Colour channel: the per-record team colour from the contract
  (`Team.color.light` / `.dark`), copied by TypeScript into inline
  custom properties and resolved by CSS via section 3b:
  - a `.vct-team-scope` element carries `--vct-team-a-light/-dark` and
    `--vct-team-b-light/-dark`; CSS resolves them to `--vct-team-a` /
    `--vct-team-b` per theme (`.vct-swatch-a` / `.vct-swatch-b` paint
    swatches, and the four-way bar fills with `var(--vct-team-a/-b)`).
  - a `.vct-team-mark` element carries `--vct-team-light/-dark`; CSS
    resolves them to `--vct-team` (`.vct-team-swatch` paints the small
    swatch beside the team name).
  - A null colour (or an element outside any scope) falls back to
    `--vct-color-team-neutral` (`#7a7a7a`).
  - Team properties are **never** used for text colour: they feed
    `background-color`, SVG `fill` of non-text shapes, and
    `border-color` only.
- Position channel (structural, not a token): team A is always
  left/first in DOM order and in any row layout; team B is always
  right/second. **Never swapped based on who is favoured.**
- Label channel (required at point of use): a visible team name (or a
  short label) sits adjacent to any swatch or mark. `SideSwatch` is
  `aria-hidden` decoration beside the named team; `TeamMark` renders the
  swatch, the logo (or monogram fallback), and the visible name together.

Explicit rule: **do not colour a team name or any other text with a team
colour; team colour alone must never be the only carrier — position and
the visible name always accompany it.**

### Regulation/overtime: colour + texture + label

- Colour channel: `--vct-color-regulation` / `--vct-color-overtime`
  (both neutral grays).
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

The four-way distribution bar (A-regulation / A-OT / B-OT /
B-regulation) composes these encodings as **A/B → team colour** (SVG
fills `var(--vct-team-a)` / `var(--vct-team-b)`) and
**regulation/overtime → texture** (flat vs the hatch) — deliberately NOT
grayscale-regulation vs grayscale-overtime with A/B left to position: the
two OT segments are adjacent, so a shared overtime treatment would erase
the A-OT | B-OT boundary and collapse the bar to three readable states.
Because a team colour can be similar on both sides (or both neutral),
the bar also draws a thin separator line at each interior segment
boundary (in `--vct-color-surface`). The in-segment labels (team names
and `"OT"`) are painted in the ordinary text ink with a
`--vct-color-surface` halo stroke (`paint-order: stroke`), so the
glyph-to-halo contrast is the text-on-surface pair (≥ 4.5:1 in both
themes) whatever team colour sits underneath; the halo-to-fill edge
keeps the 3:1 non-text guarantee the contrast test checks against every
shipped team colour in both themes.

Because `background-image` is a CSS box-model property that does not
render on SVG shape elements, the chart primitives do NOT reuse
`.vct-segment-overtime`; the SVG-native counterpart of
`--vct-texture-overtime` — same 135° angle, same
surface-raised-at-55%-opacity stripe formula, painted as a `<pattern>`
whose id is `useId()`-scoped per component instance — lives in
`components/charts/svgSupport.tsx` (`OvertimeHatchPattern`), so the CSS
texture is not orphaned by its absence from `.tsx` files. The charts
consume the team variables and the hatch; `--vct-color-overtime` remains
the HTML-side overtime gray for non-chart consumers — both stay
single-source in `tokens.css`. No `<text>` fill or stroke in the charts
references a team variable.

**(c) Test pointers.** `tokens.test.ts` — the primitive-class presence
and team-plumbing tests, the two-channel overtime test, and the
no-team-text-colour test. `contrast.test.ts` — the shipped team colours
clear 3:1 against the label halo (surface ink), and the label ink
resolves to the `text` token (≥ 4.5:1 on the surface it is outlined in).

---

## Focus visibility — §9 constraint

Visible keyboard focus is provided by the `:focus-visible` rule in
`globals.css`, consuming `--vct-focus-ring-color` /
`--vct-focus-ring-width` from `tokens.css` (an outline, not a removal —
the indicator stays visible for keyboard users). The focus-ring colour is
max-contrast ink per theme and clears 3:1 against both surfaces.
Per-component focus styling from P10+ should extend this rule, not
replace it.

**Test pointer.** `tokens.test.ts` — the `:focus-visible` test (rule
exists in `globals.css` and references the focus-ring token) plus the
focus-ring token-group test. `contrast.test.ts` — the focus-ring contrast
test.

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
| No team colour tokens with fixed values | Team colours are per record (contract v5) and enter through inline `--vct-team-*-light/-dark` properties; the CSS only defines the plumbing and the neutral fallback. |
