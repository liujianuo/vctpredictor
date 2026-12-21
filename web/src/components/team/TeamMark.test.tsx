// @vitest-environment happy-dom
// TeamMark.test.tsx — DOM tests for the team mark component: swatch,
// logo thumbnail / monogram fallback, per-record colours and load-failure
// handling (task 128 / P40, plan checklist 6).

import { cleanup, fireEvent, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { Team } from "@/data/loadArtifact";

import { TeamMark } from "./TeamMark";

/** The original happy-dom `naturalWidth` descriptor, restored after tests. */
const ORIGINAL_NATURAL_WIDTH = Object.getOwnPropertyDescriptor(
  HTMLImageElement.prototype,
  "naturalWidth",
);

/**
 * Builds a synthetic team record for one TeamMark branch.
 *
 * @param overrides - Fields to override on a logo-less, coloured default.
 * @returns A complete Team value.
 * @throws Nothing.
 */
function makeTeam(overrides: Partial<Team> = {}): Team {
  return {
    id: "101",
    name: "Team Alpha",
    tag: "ALP",
    logo: null,
    color: { light: "#123456", dark: "#abcdef" },
    ...overrides,
  };
}

/**
 * Restores happy-dom's original `naturalWidth` implementation so the
 * pre-hydration-failure test sees the default (always 0) behaviour.
 *
 * @returns Nothing.
 * @throws Nothing.
 */
function restoreNaturalWidth(): void {
  if (ORIGINAL_NATURAL_WIDTH === undefined) {
    delete (HTMLImageElement.prototype as { naturalWidth?: number })
      .naturalWidth;
  } else {
    Object.defineProperty(
      HTMLImageElement.prototype,
      "naturalWidth",
      ORIGINAL_NATURAL_WIDTH,
    );
  }
}

afterEach(() => {
  cleanup();
  restoreNaturalWidth();
});

describe("TeamMark — logo present", () => {
  beforeEach(() => {
    Object.defineProperty(HTMLImageElement.prototype, "naturalWidth", {
      configurable: true,
      get: () => 64,
    });
  });

  it("renders the logo img, swatch and visible name, with no monogram", () => {
    const { container } = render(
      <TeamMark
        team={makeTeam({ logo: "/logos/101.png" })}
      />,
    );
    const img = container.querySelector("img");
    expect(img).not.toBeNull();
    expect(img?.getAttribute("src")).toBe("/logos/101.png");
    expect(img?.getAttribute("alt")).toBe("");
    expect(img?.getAttribute("loading")).toBe("lazy");
    expect(img?.getAttribute("decoding")).toBe("async");
    expect(img?.getAttribute("width")).toBe("16");
    expect(img?.getAttribute("height")).toBe("16");
    expect(container.querySelector("[data-team-monogram]")).toBeNull();
    expect(
      container.querySelector("[data-team-name]")?.textContent,
    ).toBe("Team Alpha");
  });

  it("keeps the logo when naturalWidth is non-zero", () => {
    const { container } = render(
      <TeamMark team={makeTeam({ logo: "/logos/101.png" })} />,
    );
    expect(container.querySelector("img")).not.toBeNull();
    expect(container.querySelector("[data-team-monogram]")).toBeNull();
  });

  it("writes the per-record colour hex strings to root custom properties", () => {
    const { container } = render(<TeamMark team={makeTeam()} />);
    const root = container.firstElementChild as HTMLElement;
    expect(root.style.getPropertyValue("--vct-team-light")).toBe("#123456");
    expect(root.style.getPropertyValue("--vct-team-dark")).toBe("#abcdef");
  });

  it("writes the neutral reference when the team colour is null", () => {
    const { container } = render(
      <TeamMark team={makeTeam({ color: null })} />,
    );
    const root = container.firstElementChild as HTMLElement;
    expect(root.style.getPropertyValue("--vct-team-light")).toBe(
      "var(--vct-color-team-neutral)",
    );
    expect(root.style.getPropertyValue("--vct-team-dark")).toBe(
      "var(--vct-color-team-neutral)",
    );
  });

  it("uses the swatch only for team colour and never colours text", () => {
    const { container } = render(<TeamMark team={makeTeam()} />);
    const swatches = container.querySelectorAll(".vct-team-swatch");
    expect(swatches).toHaveLength(1);
    expect(swatches[0].getAttribute("aria-hidden")).toBe("true");
    const name = container.querySelector("[data-team-name]") as HTMLElement;
    expect(name.style.color).toBe("");
    const monogram = container.querySelector(
      "[data-team-monogram]",
    ) as HTMLElement;
    expect(monogram.style.color).toBe("");
  });

  it("lets the label prop override the visible team name", () => {
    const { container } = render(
      <TeamMark team={makeTeam()} label="Short Name" />,
    );
    expect(container.querySelector("[data-team-name]")?.textContent).toBe(
      "Short Name",
    );
  });
});

describe("TeamMark — monogram fallback", () => {
  beforeEach(() => {
    Object.defineProperty(HTMLImageElement.prototype, "naturalWidth", {
      configurable: true,
      get: () => 64,
    });
  });

  it("shows the first letter of the tag when logo is null", () => {
    const { container } = render(<TeamMark team={makeTeam()} />);
    expect(container.querySelector("img")).toBeNull();
    const monogram = container.querySelector("[data-team-monogram]");
    expect(monogram?.textContent).toBe("A");
    expect(monogram?.getAttribute("aria-hidden")).toBe("true");
  });

  it("shows the first letter of the name when tag is null", () => {
    const { container } = render(
      <TeamMark team={makeTeam({ name: "bravo", tag: null })} />,
    );
    expect(
      container.querySelector("[data-team-monogram]")?.textContent,
    ).toBe("B");
  });

  it("handles non-ASCII first code points without splitting them", () => {
    const { container: umlaut } = render(
      <TeamMark team={makeTeam({ name: "ümlaut", tag: null })} />,
    );
    expect(
      umlaut.querySelector("[data-team-monogram]")?.textContent,
    ).toBe("Ü");
    const { container: inf } = render(
      <TeamMark team={makeTeam({ tag: "∞x" })} />,
    );
    expect(inf.querySelector("[data-team-monogram]")?.textContent).toBe("∞");
  });

  it("replaces the img with the monogram after an error event", () => {
    const { container } = render(
      <TeamMark team={makeTeam({ logo: "/logos/101.png" })} />,
    );
    const img = container.querySelector("img");
    expect(img).not.toBeNull();
    if (img === null) {
      throw new Error("expected logo img");
    }
    fireEvent.error(img);
    expect(container.querySelector("img")).toBeNull();
    expect(
      container.querySelector("[data-team-monogram]")?.textContent,
    ).toBe("A");
  });
});

describe("TeamMark — pre-hydration failure (default happy-dom naturalWidth 0)", () => {
  it("shows the monogram after effects flush when the image failed", () => {
    restoreNaturalWidth();
    const { container } = render(
      <TeamMark team={makeTeam({ logo: "/logos/101.png" })} />,
    );
    expect(container.querySelector("img")).toBeNull();
    expect(
      container.querySelector("[data-team-monogram]")?.textContent,
    ).toBe("A");
  });
});

describe("TeamMark — failed logo resets on logo change (P41b)", () => {
  beforeEach(() => {
    Object.defineProperty(HTMLImageElement.prototype, "naturalWidth", {
      configurable: true,
      get: () => 64,
    });
  });

  it("shows the monogram after an error, then the new logo, then the monogram again", () => {
    const { container, rerender } = render(
      <TeamMark team={makeTeam({ logo: "/logos/101.png" })} />,
    );
    const firstImg = container.querySelector("img");
    expect(firstImg).not.toBeNull();
    if (firstImg === null) {
      throw new Error("expected logo img");
    }
    fireEvent.error(firstImg);
    expect(container.querySelector("img")).toBeNull();
    expect(
      container.querySelector("[data-team-monogram]")?.textContent,
    ).toBe("A");

    rerender(<TeamMark team={makeTeam({ logo: "/logos/202.png" })} />);
    const secondImg = container.querySelector("img");
    expect(secondImg).not.toBeNull();
    expect(secondImg?.getAttribute("src")).toBe("/logos/202.png");
    expect(container.querySelector("[data-team-monogram]")).toBeNull();

    if (secondImg === null) {
      throw new Error("expected new logo img");
    }
    fireEvent.error(secondImg);
    expect(container.querySelector("img")).toBeNull();
    expect(
      container.querySelector("[data-team-monogram]")?.textContent,
    ).toBe("A");
  });
});
