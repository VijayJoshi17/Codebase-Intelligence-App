/** Flat product mark: a code listing with one highlighted line. */
export function LogoMark({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" aria-hidden className="logo-mark">
      <rect x="0.5" y="0.5" width="19" height="19" rx="5" fill="var(--raised)" stroke="var(--hairline-strong)" />
      <rect x="4" y="5" width="9" height="1.6" rx="0.8" fill="var(--text-3)" />
      <rect x="4" y="9.2" width="12" height="1.6" rx="0.8" fill="var(--accent)" />
      <rect x="4" y="13.4" width="7" height="1.6" rx="0.8" fill="var(--text-3)" />
    </svg>
  );
}
