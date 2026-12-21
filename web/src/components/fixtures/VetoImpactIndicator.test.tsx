// @vitest-environment happy-dom
// VetoImpactIndicator.test.tsx — DOM tests for the v7 veto-impact label.

import axe from "axe-core";
import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { VetoImpactLevel } from "@/data/loadArtifact";

import {
  VETO_IMPACT_DESCRIPTION,
  VETO_IMPACT_LABEL,
  VETO_IMPACT_LEVEL_DESCRIPTIONS,
  VetoImpactIndicator,
} from "./VetoImpactIndicator";

const LEVELS: VetoImpactLevel[] = ["low", "moderate", "high"];

describe("VetoImpactIndicator — label, meter and description", () => {
  it("renders the label and 1/2/3 filled segments per level", () => {
    const expectedFilled: Record<VetoImpactLevel, number> = {
      low: 1,
      moderate: 2,
      high: 3,
    };
    for (const level of LEVELS) {
      const { container, unmount } = render(
        <VetoImpactIndicator level={level} />,
      );
      const wrapper = container.querySelector(`[data-veto-impact="${level}"]`);
      expect(wrapper).not.toBeNull();
      expect(wrapper?.textContent).toContain(
        `${VETO_IMPACT_LABEL}: ${level}`,
      );
      const segments = Array.from(
        container.querySelectorAll("[data-filled]"),
      );
      expect(segments).toHaveLength(3);
      expect(
        segments.filter((s) => s.getAttribute("data-filled") === "true"),
      ).toHaveLength(expectedFilled[level]);
      unmount();
    }
  });

  it("renders the meter aria-hidden and the description sr-only in compact", () => {
    const { container } = render(
      <VetoImpactIndicator level="moderate" />,
    );
    const meter = container.querySelector(
      '[data-veto-impact="moderate"] > [aria-hidden="true"]',
    );
    expect(meter).not.toBeNull();
    const description = container.querySelector(".sr-only");
    expect(description?.textContent).toBe(
      `${VETO_IMPACT_DESCRIPTION} ${VETO_IMPACT_LEVEL_DESCRIPTIONS.moderate}`,
    );
  });

  it("renders a visible description in the full variant", () => {
    const { container } = render(
      <VetoImpactIndicator level="high" variant="full" />,
    );
    expect(container.querySelector(".sr-only")).toBeNull();
    const text = container.textContent ?? "";
    expect(text).toContain(VETO_IMPACT_DESCRIPTION);
    expect(text).toContain(VETO_IMPACT_LEVEL_DESCRIPTIONS.high);
  });

  it("renders no title attribute and passes axe", async () => {
    const { container } = render(
      <VetoImpactIndicator level="low" variant="full" />,
    );
    expect(container.querySelector("[title]")).toBeNull();
    const results = await axe.run(container, {
      rules: { "color-contrast": { enabled: false } },
    });
    expect(results.violations).toEqual([]);
  });
});
