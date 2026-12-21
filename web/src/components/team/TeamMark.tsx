"use client";

/*
 * TeamMark.tsx — a team's swatch, VLR logo thumbnail (or monogram
 * fallback) and visible name (task 128 / P40, design decision D7).
 *
 * The mark always takes the `Team` object from the record it is drawing
 * (per-record contract v5 colours are resolved per fixture/result, so a
 * global team lookup would show the wrong colour in a clash record).
 * Team colour paints ONLY the small swatch; the name is ordinary text
 * colour and is never team-coloured.
 *
 * `"use client"` is needed for the image-load-error state. The logo
 * `<img>` is rendered on the server and on the first client render (no
 * hydration mismatch); the effect catches an error that fired before
 * hydration attached React's `onError`, when `img.complete` is true and
 * `naturalWidth` is 0. The failed state records the failed `logo` path
 * (`failedLogo`), not a boolean, so a different logo resets the fallback
 * automatically without an extra effect (P41b polish).
 */

import { useEffect, useRef, useState, type JSX } from "react";

import type { Team } from "@/data/loadArtifact";

import { teamColorVars } from "./teamColors";

/** Props of the team mark (see the component doc). */
export interface TeamMarkProps {
  /**
   * The team record from the fixture/result being drawn: supplies the
   * profile-colour pair, the logo path (or null) and the monogram source.
   */
  team: Team;
  /**
   * Visible name text; defaults to `team.name`. Used when a call site
   * needs a shorter or custom label.
   */
  label?: string;
  /** Optional layout classes appended to the root `<span>`. */
  className?: string;
}

/**
 * Returns the single-code-point monogram initial for a team.
 *
 * Picks the first code point of `team.tag ?? team.name` (so non-ASCII
 * characters are not split into surrogate halves) and upper-cases it with
 * `toLocaleUpperCase()` in JavaScript rather than CSS `text-transform`.
 *
 * @param team - The team record whose tag (or name) supplies the initial.
 * @returns The upper-cased first code point, or `"?"` when the source is
 *   empty.
 * @throws Nothing.
 */
function monogramInitial(team: Team): string {
  const source = team.tag ?? team.name;
  const first = Array.from(source)[0];
  return first === undefined ? "?" : first.toLocaleUpperCase();
}

/**
 * Renders a team mark: a team-colour swatch, the team's logo thumbnail at
 * text height (or a monogram fallback when the logo is missing or failed
 * to load), and the visible team name.
 *
 * @param props.team - The per-record team object (colour, logo, tag/name).
 * @param props.label - Visible name override; defaults to `team.name`.
 * @param props.className - Optional layout classes for the root span.
 * @returns An inline-flex `<span class="vct-team-mark">` carrying the
 *   inline `--vct-team-light/-dark` properties, containing the
 *   `aria-hidden` swatch, either the decorative (`alt=""`) logo image or
 *   the `aria-hidden` monogram box, and the visible `data-team-name`
 *   name span. Team colour is never applied to text. A failed logo falls
 *   back to the monogram until the `team.logo` value changes.
 * @throws Nothing.
 */
export function TeamMark({
  team,
  label,
  className,
}: TeamMarkProps): JSX.Element {
  const [failedLogo, setFailedLogo] = useState<string | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const visibleLabel = label ?? team.name;
  const showImage = team.logo !== null && failedLogo !== team.logo;

  useEffect(() => {
    const img = imgRef.current;
    if (img !== null && img.complete && img.naturalWidth === 0) {
      setFailedLogo(team.logo);
    }
  }, [team.logo]);

  const rootClass =
    "vct-team-mark inline-flex items-baseline gap-[0.3em]" +
    (className === undefined ? "" : ` ${className}`);

  return (
    <span className={rootClass} style={teamColorVars("vct-team", team.color)}>
      <span
        aria-hidden="true"
        data-team-swatch
        className="vct-team-swatch inline-block h-[0.9em] w-[0.3em] rounded-[1px] self-center"
      />
      {showImage ? (
        // eslint-disable-next-line @next/next/no-img-element -- fixed 64x64 static-export asset, not optimised
        <img
          ref={imgRef}
          src={team.logo ?? ""}
          alt=""
          width={16}
          height={16}
          loading="lazy"
          decoding="async"
          data-team-logo
          onError={() => setFailedLogo(team.logo)}
          className="h-[1em] w-[1em] self-center rounded-[2px] bg-[var(--vct-logo-plate)] p-px object-contain"
        />
      ) : (
        <span
          aria-hidden="true"
          data-team-monogram
          className="inline-flex h-[1em] w-[1em] items-center justify-center self-center rounded-[2px] border border-border text-muted"
        >
          <span className="text-[0.6em] leading-none">
            {monogramInitial(team)}
          </span>
        </span>
      )}
      <span data-team-name>{visibleLabel}</span>
    </span>
  );
}
