// @vitest-environment happy-dom
// PageShell.test.tsx — P41b site navigation shell and tab-bar tests.

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { PageShell } from "./PageShell";
import { SiteNav } from "./SiteNav";

afterEach(() => {
  cleanup();
});

/**
 * Strips one trailing slash from an href for comparison (next/link drops the
 * slash under Vitest because `trailingSlash` config is not loaded there).
 *
 * @param href - The rendered href attribute, or null.
 * @returns The href with one trailing slash removed, or null unchanged.
 * @throws Nothing.
 */
function normalizeHref(href: string | null): string | null {
  if (href === null || href === "/") {
    return href;
  }
  return href.replace(/\/$/, "");
}

describe("SiteNav", () => {
  it("renders the four tabs in order with their hrefs", () => {
    const { container } = render(<SiteNav active="home" />);
    const links = Array.from(container.querySelectorAll("nav a"));
    expect(links.map((a) => a.textContent)).toEqual([
      "Home",
      "Events",
      "Past events",
      "Methodology",
    ]);
    expect(links.map((a) => normalizeHref(a.getAttribute("href")))).toEqual([
      "/",
      "/events",
      "/past",
      "/methodology",
    ]);
  });

  it("marks exactly the active top-level tab with aria-current=page", () => {
    for (const [active, label] of [
      ["home", "Home"],
      ["events", "Events"],
      ["past", "Past events"],
      ["methodology", "Methodology"],
    ] as const) {
      const { container, unmount } = render(<SiteNav active={active} />);
      const current = container.querySelectorAll("[aria-current]");
      expect(current).toHaveLength(1);
      expect(current[0].textContent).toBe(label);
      expect(current[0].getAttribute("aria-current")).toBe("page");
      unmount();
    }
  });

  it("uses aria-current=true for a sub-page section flag", () => {
    const { container } = render(
      <SiteNav active="events" currentIs="section" />,
    );
    const current = container.querySelectorAll("[aria-current]");
    expect(current).toHaveLength(1);
    expect(current[0].textContent).toBe("Events");
    expect(current[0].getAttribute("aria-current")).toBe("true");
  });

  it("emits no aria-current when active is null", () => {
    const { container } = render(<SiteNav active={null} />);
    expect(container.querySelector("[aria-current]")).toBeNull();
  });
});

describe("PageShell", () => {
  it("renders the skip link, a banner header with the nav and main#main", () => {
    const { container } = render(
      <PageShell active="home">
        <h1>Body heading</h1>
      </PageShell>,
    );
    const skip = container.querySelector('a[href="#main"]');
    expect(skip?.textContent).toBe("Skip to content");
    const header = container.querySelector("header");
    expect(header?.querySelector('nav[aria-label="Main"]')).not.toBeNull();
    const main = container.querySelector("main#main");
    expect(main).not.toBeNull();
    expect(main?.querySelector("h1")?.textContent).toBe("Body heading");
    const wordmark = header?.querySelector('a[href="/"]');
    expect(wordmark?.textContent).toBe("VCT Predictor");
  });

  it("puts ArtifactStateNotices first inside main when generatedAt is given", () => {
    const { container } = render(
      <PageShell active="home" generatedAt="2026-09-01T00:00:00">
        <h1>Body</h1>
      </PageShell>,
    );
    const main = container.querySelector("main#main");
    const first = main?.firstElementChild;
    expect(
      first?.hasAttribute("data-freshness-line") ||
        first?.hasAttribute("data-stale-artifact-banner"),
    ).toBe(true);
  });

  it("omits artifact notices when generatedAt is absent", () => {
    const { container } = render(
      <PageShell active={null}>
        <h1>Body</h1>
      </PageShell>,
    );
    expect(
      container.querySelector(
        "[data-freshness-line], [data-stale-artifact-banner]",
      ),
    ).toBeNull();
  });

  it("never uses an overflow-x class", () => {
    const { container } = render(
      <PageShell active="past" generatedAt="2026-09-01T00:00:00">
        <h1>Body</h1>
      </PageShell>,
    );
    for (const el of Array.from(container.querySelectorAll("[class]"))) {
      expect(el.getAttribute("class") ?? "").not.toContain("overflow-x");
    }
  });
});
