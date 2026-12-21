// teamColors.test.ts — unit tests for the inline team-colour custom
// property helpers (task 128 / P40, plan checklist 5).

import { describe, expect, it } from "vitest";

import type { Team, TeamColor } from "@/data/loadArtifact";

import { TEAM_SCOPE_CLASS, teamColorVars, teamScopeStyle } from "./teamColors";

/** A representative non-null team colour pair. */
const COLOR: TeamColor = { light: "#112233", dark: "#aabbcc" };

/**
 * Builds a minimal `Team` record for scope tests.
 *
 * @param id - Stable team id.
 * @param color - The team's colour pair, or null.
 * @returns A complete Team value with null logo/tag defaults.
 * @throws Nothing.
 */
function makeTeam(id: string, color: TeamColor | null): Team {
  return { id, name: `Team ${id}`, tag: null, logo: null, color };
}

/**
 * Reads an arbitrary custom property from a React `CSSProperties` result
 * via a plain string-keyed view.
 *
 * @param style - The result of `teamColorVars` or `teamScopeStyle`.
 * @param property - The custom property name, e.g. `"--vct-team-light"`.
 * @returns The stored value, or undefined when absent.
 * @throws Nothing.
 */
function prop(style: object, property: string): string | undefined {
  return (style as Record<string, string | undefined>)[property];
}

describe("teamColorVars", () => {
  it("writes both theme hex strings verbatim for a non-null colour", () => {
    const style = teamColorVars("vct-team", COLOR);
    expect(Object.keys(style)).toEqual([
      "--vct-team-light",
      "--vct-team-dark",
    ]);
    expect(prop(style, "--vct-team-light")).toBe("#112233");
    expect(prop(style, "--vct-team-dark")).toBe("#aabbcc");
  });

  it("writes the neutral reference for both themes when colour is null", () => {
    const style = teamColorVars("vct-team", null);
    expect(Object.keys(style)).toEqual([
      "--vct-team-light",
      "--vct-team-dark",
    ]);
    expect(prop(style, "--vct-team-light")).toBe(
      "var(--vct-color-team-neutral)",
    );
    expect(prop(style, "--vct-team-dark")).toBe(
      "var(--vct-color-team-neutral)",
    );
  });

  it("always emits exactly two keys for any prefix", () => {
    const style = teamColorVars("vct-team-a", COLOR);
    expect(Object.keys(style)).toHaveLength(2);
    expect(prop(style, "--vct-team-a-light")).toBe("#112233");
    expect(prop(style, "--vct-team-a-dark")).toBe("#aabbcc");
  });
});

describe("teamScopeStyle", () => {
  it("merges four custom properties for two coloured teams", () => {
    const style = teamScopeStyle(
      makeTeam("1", COLOR),
      makeTeam("2", { light: "#445566", dark: "#ddeeff" }),
    );
    expect(Object.keys(style)).toHaveLength(4);
    expect(prop(style, "--vct-team-a-light")).toBe("#112233");
    expect(prop(style, "--vct-team-a-dark")).toBe("#aabbcc");
    expect(prop(style, "--vct-team-b-light")).toBe("#445566");
    expect(prop(style, "--vct-team-b-dark")).toBe("#ddeeff");
  });

  it("fills only the null side with the neutral reference", () => {
    const style = teamScopeStyle(makeTeam("1", null), makeTeam("2", COLOR));
    expect(prop(style, "--vct-team-a-light")).toBe(
      "var(--vct-color-team-neutral)",
    );
    expect(prop(style, "--vct-team-a-dark")).toBe(
      "var(--vct-color-team-neutral)",
    );
    expect(prop(style, "--vct-team-b-light")).toBe("#112233");
    expect(prop(style, "--vct-team-b-dark")).toBe("#aabbcc");
  });

  it("fills all four properties neutrally when both colours are null", () => {
    const style = teamScopeStyle(makeTeam("1", null), makeTeam("2", null));
    for (const key of [
      "--vct-team-a-light",
      "--vct-team-a-dark",
      "--vct-team-b-light",
      "--vct-team-b-dark",
    ]) {
      expect(prop(style, key)).toBe("var(--vct-color-team-neutral)");
    }
  });

  it("exports the scope class name used by the views", () => {
    expect(TEAM_SCOPE_CLASS).toBe("vct-team-scope");
  });
});
