/*
 * SideSwatch.tsx — a small A/B team-colour swatch for sentences that name
 * one side only (task 128 / P40, design decision D8).
 *
 * Reads the resolved `--vct-team-a` / `--vct-team-b` custom properties from
 * the enclosing `.vct-team-scope` (neutral outside any scope, via the
 * :root fallback in tokens.css section 3b). Decorative only: it is
 * `aria-hidden`, and the adjacent team name carries the meaning.
 */

import type { JSX } from "react";

/** Props of the A/B side swatch. */
export interface SideSwatchProps {
  /** Which side of the record the swatch represents (`"a"` or `"b"`). */
  side: "a" | "b";
}

/**
 * Renders a small inline swatch painted with the enclosing scope's team
 * colour for the given side.
 *
 * @param props.side - `"a"` or `"b"`, selecting `vct-swatch-a` /
 *   `vct-swatch-b` (and the `data-side-swatch` attribute used by tests).
 * @returns An `aria-hidden` inline `<span>` with the side-specific swatch
 *   class and a small right margin so it separates from adjacent text.
 *   Outside a team scope it falls back to the neutral token.
 * @throws Nothing.
 */
export function SideSwatch({ side }: SideSwatchProps): JSX.Element {
  return (
    <span
      aria-hidden="true"
      data-side-swatch={side}
      className={
        "vct-swatch-" + side + " inline-block h-[0.8em] w-[0.3em] rounded-[1px] mr-[0.3em]"
      }
    />
  );
}
