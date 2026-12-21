// @vitest-environment happy-dom
// ResultsList.test.tsx — P34 home results list tests, backed by the
// committed dev artifact corpus.

import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Artifact, CompletedFixture } from "@/data/loadArtifact";
import { matchHref } from "@/routes";

import {
  groupResultsByEvent,
  ResultRowList,
  ResultsList,
} from "./ResultsList";

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error / JSON.parse error on missing or
 *   malformed content.
 */
function readArtifact(fileName: string): Artifact {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    fileName,
  );
  return JSON.parse(readFileSync(fixturePath, "utf8")) as Artifact;
}

/**
 * Strips one trailing slash from an href for comparison.
 *
 * @param href - The rendered href attribute, or null.
 * @returns The href with one trailing slash removed, or null unchanged.
 * @throws Nothing.
 */
function normalizeHref(href: string | null): string | null {
  return href === null ? null : href.replace(/\/$/, "");
}

/**
 * Deep-clones a result record for in-test mutation.
 *
 * @param result - The completed match record to clone.
 * @returns A structural clone safe to mutate.
 * @throws Nothing.
 */
function cloneResult(result: CompletedFixture): CompletedFixture {
  return JSON.parse(JSON.stringify(result)) as CompletedFixture;
}

/**
 * Finds the rendered row for one match id.
 *
 * @param container - The rendered list container.
 * @param matchId - The match id to look for.
 * @returns The row `<li>` whose link targets that id, or null.
 * @throws Nothing.
 */
function rowFor(
  container: HTMLElement,
  matchId: string,
): HTMLLIElement | null {
  const target = normalizeHref(matchHref(matchId));
  const link = Array.from(container.querySelectorAll("a")).find(
    (a) => normalizeHref(a.getAttribute("href")) === target,
  );
  return (link?.closest("li") as HTMLLIElement | null) ?? null;
}

const DEV = readArtifact("dev_artifact.json");
const RESULT_9201 = DEV.results[0];
const RESULT_9202 = DEV.results[1];

afterEach(() => {
  cleanup();
});

describe("ResultsList — empty state", () => {
  it("renders the no-matches message", () => {
    const { container } = render(<ResultsList results={[]} />);
    expect(container.textContent).toBe("No finished matches yet.");
    expect(container.querySelector("li")).toBeNull();
  });
});

describe("groupResultsByEvent", () => {
  it("groups in first-appearance order and keeps input order inside a group", () => {
    const first = cloneResult(RESULT_9201);
    first.match_id = "x1";
    first.event = "X";
    const second = cloneResult(RESULT_9202);
    second.match_id = "y1";
    second.event = "Y";
    const third = cloneResult(RESULT_9201);
    third.match_id = "x2";
    third.event = "X";

    const groups = groupResultsByEvent([first, second, third]);
    expect(groups.map((g) => g.event)).toEqual(["X", "Y"]);
    expect(groups[0].results.map((r) => r.match_id)).toEqual(["x1", "x2"]);
    expect(groups[1].results.map((r) => r.match_id)).toEqual(["y1"]);
  });
});

describe("ResultsList — grouped rendering", () => {
  it("renders one h3 per event in first-appearance order with one row link each", () => {
    const first = cloneResult(RESULT_9201);
    first.match_id = "x1";
    first.event = "X";
    const second = cloneResult(RESULT_9202);
    second.match_id = "y1";
    second.event = "Y";
    const third = cloneResult(RESULT_9201);
    third.match_id = "x2";
    third.event = "X";

    const { container } = render(
      <ResultsList results={[first, second, third]} />,
    );
    const headings = Array.from(container.querySelectorAll("h3")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["X", "Y"]);
    const sections = container.querySelectorAll("section");
    expect(sections).toHaveLength(2);
    expect(sections[0].querySelectorAll("li")).toHaveLength(2);
    expect(sections[1].querySelectorAll("li")).toHaveLength(1);

    for (const result of [first, second, third]) {
      const row = rowFor(container, result.match_id);
      expect(row).not.toBeNull();
      const links = row?.querySelectorAll("a") ?? [];
      expect(links).toHaveLength(1);
      expect(normalizeHref(links[0].getAttribute("href"))).toBe(
        normalizeHref(matchHref(result.match_id)),
      );
    }
  });

  it("renders each result row's two team marks in A,B order", () => {
    const { container } = render(
      <ResultsList results={[RESULT_9201]} />,
    );
    const row = rowFor(container, "9201");
    const names = Array.from(
      row?.querySelectorAll("[data-team-name]") ?? [],
    ).map((el) => el.textContent);
    expect(names).toEqual([RESULT_9201.team_a.name, RESULT_9201.team_b.name]);
    expect(row?.querySelectorAll("[data-team-swatch]")).toHaveLength(2);
    expect(row?.querySelectorAll("[data-team-monogram]")).toHaveLength(2);
    const link = row?.querySelector("a");
    const linkText = (link?.textContent ?? "").replace(/\s+/g, " ").trim();
    expect(linkText).toContain(RESULT_9201.team_a.name);
    expect(linkText).toContain("vs");
    expect(linkText).toContain(RESULT_9201.team_b.name);
    expect(linkText.indexOf(RESULT_9201.team_a.name)).toBeLessThan(
      linkText.indexOf("vs"),
    );
    expect(linkText.indexOf("vs")).toBeLessThan(
      linkText.indexOf(RESULT_9201.team_b.name),
    );
  });

  it("renders 9201 with its final score, winner and verdict", () => {
    const { container } = render(
      <ResultsList results={[RESULT_9201]} />,
    );
    const row = rowFor(container, "9201");
    const text = row?.textContent ?? "";
    expect(text).toContain("Final 2–1");
    expect(text).toContain("Team Alpha won");
    expect(text).toContain("✓ Correct");
    expect(text).not.toContain("Live");
    expect(text).not.toContain("Retrospective");
  });

  it("renders 9202 as No forecast with no verdict", () => {
    const { container } = render(
      <ResultsList results={[RESULT_9202]} />,
    );
    const row = rowFor(container, "9202");
    expect(row?.textContent).toContain("No forecast");
    expect(row?.querySelector("[data-verdict]")).toBeNull();
  });

  it("renders ✗ Wrong when correct_winner is false", () => {
    const clone = cloneResult(RESULT_9201);
    if (clone.comparison !== null) {
      clone.comparison.correct_winner = false;
    }
    const { container } = render(<ResultsList results={[clone]} />);
    const row = rowFor(container, clone.match_id);
    expect(row?.textContent).toContain("✗ Wrong");
  });
});

describe("ResultRowList (P41b)", () => {
  it("renders a flat list of rows with no event heading", () => {
    const { container } = render(
      <ResultRowList results={[RESULT_9201, RESULT_9202]} />,
    );
    expect(container.querySelectorAll("li")).toHaveLength(2);
    expect(container.querySelector("h3")).toBeNull();
    expect(container.querySelector("section")).toBeNull();
    const firstRow = rowFor(container, "9201");
    const secondRow = rowFor(container, "9202");
    expect(firstRow).not.toBeNull();
    expect(secondRow).not.toBeNull();
  });
});
