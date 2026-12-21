// @vitest-environment happy-dom
// SideSwatch.test.tsx — DOM tests for the A/B sentence swatch (task 128 /
// P40, plan checklist 6).

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { SideSwatch } from "./SideSwatch";

afterEach(() => {
  cleanup();
});

describe("SideSwatch", () => {
  it("renders an aria-hidden A swatch with the side class", () => {
    const { container } = render(<SideSwatch side="a" />);
    const swatch = container.firstElementChild;
    expect(swatch?.getAttribute("aria-hidden")).toBe("true");
    expect(swatch?.getAttribute("data-side-swatch")).toBe("a");
    expect(swatch?.className).toContain("vct-swatch-a");
  });

  it("renders an aria-hidden B swatch with the side class", () => {
    const { container } = render(<SideSwatch side="b" />);
    const swatch = container.firstElementChild;
    expect(swatch?.getAttribute("aria-hidden")).toBe("true");
    expect(swatch?.getAttribute("data-side-swatch")).toBe("b");
    expect(swatch?.className).toContain("vct-swatch-b");
  });
});
