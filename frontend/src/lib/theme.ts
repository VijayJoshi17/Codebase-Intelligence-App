import { useSyncExternalStore } from "react";

/** What the user picked. "system" follows the OS light/dark setting. */
export type ThemeMode = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";

const STORAGE_KEY = "codeintel-theme";
const MODES: ThemeMode[] = ["system", "light", "dark"];
const listeners = new Set<() => void>();

function systemQuery(): MediaQueryList | null {
  return typeof window !== "undefined" && window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;
}

function readStored(): ThemeMode {
  try {
    const value = localStorage.getItem(STORAGE_KEY) as ThemeMode | null;
    return value && MODES.includes(value) ? value : "system";
  } catch {
    return "system"; // storage disabled
  }
}

let mode: ThemeMode = readStored();

export function resolveTheme(m: ThemeMode): ResolvedTheme {
  if (m !== "system") return m;
  return systemQuery()?.matches ? "light" : "dark";
}

function apply(): void {
  document.documentElement.dataset.theme = resolveTheme(mode);
}

function emit(): void {
  apply();
  listeners.forEach((listener) => listener());
}

export function setThemeMode(next: ThemeMode): void {
  mode = next;
  try {
    localStorage.setItem(STORAGE_KEY, next);
  } catch {
    /* not persisted */
  }
  emit();
}

// Follow OS changes while in "system" mode.
systemQuery()?.addEventListener("change", () => {
  if (mode === "system") emit();
});
apply();

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useThemeMode(): [ThemeMode, (mode: ThemeMode) => void] {
  return [useSyncExternalStore(subscribe, () => mode), setThemeMode];
}

/** The theme actually shown; use it to redraw anything that reads CSS colors once (e.g. canvases). */
export function useResolvedTheme(): ResolvedTheme {
  return useSyncExternalStore(subscribe, () => resolveTheme(mode));
}
