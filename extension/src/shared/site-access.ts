/**
 * Site access policy for SponsorSkipperNet.
 *
 * No website is enabled by default: every site, YouTube included, stays
 * disabled until the user explicitly opts in from the popup, and opted-in
 * hostnames are persisted in `ExtensionSettings.enabledSites`.
 */

export const DEFAULT_ENABLED_ROOT_DOMAINS = [] as const;

export function normalizeHostname(raw: string | null | undefined): string {
  if (typeof raw !== "string") return "";
  let host = raw.trim().toLowerCase();
  while (host.endsWith(".")) {
    host = host.slice(0, -1);
  }
  return host;
}

export function extractSupportedHostname(rawUrl: string | null | undefined): string | null {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) return null;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    const host = normalizeHostname(parsed.hostname);
    return host || null;
  } catch {
    return null;
  }
}

export function isDefaultEnabledSite(hostname: string | null | undefined): boolean {
  const host = normalizeHostname(hostname);
  if (!host) return false;
  return DEFAULT_ENABLED_ROOT_DOMAINS.some(
    (root) => host === root || host.endsWith(`.${root}`)
  );
}

export function sanitizeEnabledSites(rawSites: unknown): string[] {
  if (!Array.isArray(rawSites)) return [];
  const unique = new Set<string>();
  for (const item of rawSites) {
    if (typeof item !== "string") continue;
    const host = normalizeHostname(item);
    if (!host || isDefaultEnabledSite(host)) continue;
    if (/[\s/*?]/.test(host)) continue;
    unique.add(host);
  }
  return Array.from(unique).sort((a, b) => a.localeCompare(b));
}

export function isSiteEnabled(
  hostname: string | null | undefined,
  enabledSites: readonly string[] | null | undefined
): boolean {
  const host = normalizeHostname(hostname);
  if (!host) return false;
  if (isDefaultEnabledSite(host)) return true;
  if (!Array.isArray(enabledSites) || enabledSites.length === 0) return false;
  for (const entry of enabledSites) {
    if (normalizeHostname(entry) === host) {
      return true;
    }
  }
  return false;
}

/** Extra origins a root domain needs beyond its own match patterns: video CDNs the
 *  extension actually fetches bytes from. Kept out of the manifest's static permissions
 *  so nothing is granted until the user opts that site in. */
const COMPANION_ORIGINS: Record<string, readonly string[]> = {
  "youtube.com": ["*://*.googlevideo.com/*"],
};

export function buildPermissionOrigins(hostname: string): string[] {
  const host = normalizeHostname(hostname);
  const origins = buildMatchPatternsForHostnames([host]);
  if (!host) return origins;
  for (const [root, extra] of Object.entries(COMPANION_ORIGINS)) {
    if (host === root || host.endsWith(`.${root}`)) {
      origins.push(...extra);
    }
  }
  return origins;
}

export function addEnabledSite(
  enabledSites: readonly string[] | null | undefined,
  hostname: string
): string[] {
  const host = normalizeHostname(hostname);
  const base = sanitizeEnabledSites(enabledSites);
  if (!host || isDefaultEnabledSite(host) || /[\s/*?]/.test(host)) {
    return base;
  }
  return sanitizeEnabledSites([...base, host]);
}

export function removeEnabledSite(
  enabledSites: readonly string[] | null | undefined,
  hostname: string
): string[] {
  const host = normalizeHostname(hostname);
  const base = sanitizeEnabledSites(enabledSites);
  if (!host) return base;
  return base.filter((item) => item !== host);
}

/**
 * Build Chromium MV3 match patterns for dynamically registered custom sites.
 * Skips IPv6 bracket literals and malformed hosts that Chromium match patterns reject.
 */
export function buildMatchPatternsForHostnames(hostnames: readonly string[]): string[] {
  const patterns: string[] = [];
  for (const host of sanitizeEnabledSites(hostnames)) {
    if (host.includes(":") || host.includes("[") || host.includes("]")) {
      continue;
    }
    patterns.push(`http://${host}/*`, `https://${host}/*`);
  }
  return patterns;
}
