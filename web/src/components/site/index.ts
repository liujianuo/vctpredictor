/*
 * index.ts — barrel for the P41b site navigation shell.
 *
 * Exports `PageShell` (header, skip link, main container) and `SiteNav`
 * (the primary tab bar) plus their prop types.
 */

export {
  PageShell,
  type PageShellProps,
} from "./PageShell";
export {
  SiteNav,
  type NavCurrentIs,
  type NavTab,
  type SiteNavProps,
} from "./SiteNav";
