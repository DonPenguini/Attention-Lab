"use client";
import { useState } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import type { TokenInfo, TopTokenProb } from "@/lib/types";

export interface AttentionSnapshot {
  tokens: TokenInfo[]; // sequence at capture time
  queryIndex: number;
  keyIndex: number;
  originalRow: number[];
  modifiedRow: number[];
  originalTop: TopTokenProb[];
  modifiedTop: TopTokenProb[];
}

export function PanelShell({
  title,
  subtitle,
  onClose,
  children,
}: {
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <div className="animate-popup-in fixed bottom-20 right-4 z-40 flex max-h-[min(520px,calc(100vh-7rem))] w-[340px] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-2xl border border-white/12 bg-[#101012]/97 shadow-[0_24px_60px_-12px_rgba(0,0,0,0.85)] backdrop-blur md:right-6">
      <div className="flex items-start justify-between gap-2 border-b border-white/[0.07] px-4 py-3">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-zinc-300">{title}</p>
          {subtitle && <p className="mt-0.5 text-[11px] leading-relaxed text-zinc-500">{subtitle}</p>}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close panel"
          className="-mr-1 -mt-0.5 rounded-md p-1 text-zinc-500 transition-colors hover:bg-white/[0.07] hover:text-zinc-200"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="overflow-y-auto px-4 py-3">{children}</div>
    </div>
  );
}

function BeforeAfterToggle({ value, onChange }: { value: "before" | "after"; onChange: (v: "before" | "after") => void }) {
  return (
    <div className="mb-3 flex rounded-lg border border-white/10 bg-white/[0.03] p-0.5" role="tablist" aria-label="Before or after intervention">
      {(["before", "after"] as const).map((v) => (
        <button
          key={v}
          role="tab"
          aria-selected={value === v}
          type="button"
          onClick={() => onChange(v)}
          className={cn(
            "h-7 flex-1 rounded-md text-xs font-medium capitalize transition-colors",
            value === v ? (v === "after" ? "bg-amber-400/90 text-black" : "bg-zinc-200 text-black") : "text-zinc-400 hover:text-zinc-100"
          )}
        >
          {v}
        </button>
      ))}
    </div>
  );
}

export function AttentionInspector({ snapshot, onClose }: { snapshot: AttentionSnapshot | null; onClose: () => void }) {
  const [mode, setMode] = useState<"before" | "after">("after");
  const row = snapshot ? (mode === "after" ? snapshot.modifiedRow : snapshot.originalRow) : null;
  return (
    <PanelShell
      title="Attention distribution"
      subtitle={
        snapshot
          ? `Query #${snapshot.queryIndex} “${snapshot.tokens[snapshot.queryIndex]?.text.trim() ?? ""}” → previous tokens`
          : "No intervention applied yet — right-click a token to intervene."
      }
      onClose={onClose}
    >
      {!snapshot ? (
        <p className="py-6 text-center text-[13px] leading-relaxed text-zinc-500">
          Right-click any token in the text, set a bias, and apply. Its real attention distribution (before vs after)
          will appear here.
        </p>
      ) : (
        <>
          <BeforeAfterToggle value={mode} onChange={setMode} />
          <div className="space-y-1.5">
            {snapshot.tokens
              .filter((t) => t.index <= snapshot.queryIndex)
              .map((t) => {
                const w = row?.[t.index] ?? 0;
                const isKey = t.index === snapshot.keyIndex;
                return (
                  <div key={t.index} className="flex items-center gap-2 text-xs">
                    <span className={cn("w-24 shrink-0 truncate font-mono", isKey ? "text-amber-200" : "text-zinc-400")}>
                      #{t.index} {t.text.trim() || "∅"}
                      {isKey ? " ←" : ""}
                    </span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/[0.07]">
                      <div
                        className={cn(
                          "h-full rounded-full transition-all duration-300",
                          isKey ? "bg-gradient-to-r from-amber-500 to-amber-300" : mode === "after" ? "bg-sky-400/80" : "bg-zinc-500"
                        )}
                        style={{ width: `${Math.min(100, w * 100)}%` }}
                      />
                    </div>
                    <span className={cn("w-14 shrink-0 text-right font-mono", isKey ? "text-amber-200" : "text-zinc-500")}>
                      {w.toFixed(3)}
                    </span>
                  </div>
                );
              })}
          </div>
          <p className="pt-3 text-[11px] leading-relaxed text-zinc-600">
            Row sums to 1 over causally allowed keys. Snapshot taken when the intervention was last applied/refreshed.
          </p>

          {/* Next-word prediction, before vs after — shown alongside attention values. */}
          <div className="mt-4 border-t border-white/[0.07] pt-3">
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
              Next word prediction
            </p>
            <div className="grid grid-cols-2 gap-3">
              {(
                [
                  ["Before", snapshot.originalTop, "text-zinc-300", "bg-zinc-500"],
                  ["After", snapshot.modifiedTop, "text-amber-200", "bg-gradient-to-r from-amber-500 to-amber-300"],
                ] as const
              ).map(([label, tops, textCls, barCls]) => {
                const maxP = Math.max(...tops.map((t) => t.prob), 1e-9);
                return (
                  <div key={label}>
                    <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">{label}</p>
                    <div className="space-y-1.5">
                      {tops.slice(0, 3).map((t) => (
                        <div key={t.token_id} className="flex items-center gap-1.5 text-xs">
                          <span className={cn("w-14 shrink-0 truncate font-mono", textCls)}>{t.text.trim() || "∅"}</span>
                          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/[0.07]">
                            <div className={cn("h-full rounded-full", barCls)} style={{ width: `${Math.max(2, (t.prob / maxP) * 100)}%` }} />
                          </div>
                          <span className="w-11 shrink-0 text-right font-mono text-zinc-400">{(t.prob * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                      {tops.length === 0 && <p className="text-xs text-zinc-600">—</p>}
                    </div>
                  </div>
                );
              })}
            </div>
            {snapshot.originalTop[0] && snapshot.modifiedTop[0] && (
              <p className="pt-2.5 text-[11px] leading-relaxed text-zinc-500">
                {snapshot.originalTop[0].token_id === snapshot.modifiedTop[0].token_id ? (
                  <>
                    Top prediction unchanged (“{snapshot.modifiedTop[0].text.trim()}”), but its probability moved from{" "}
                    <span className="text-zinc-300">
                      {(snapshot.originalTop[0].prob * 100).toFixed(1)}% → {(snapshot.modifiedTop[0].prob * 100).toFixed(1)}%
                    </span>
                    .
                  </>
                ) : (
                  <>
                    Top prediction flipped: <span className="text-zinc-200">“{snapshot.originalTop[0].text.trim()}”</span> →{" "}
                    <span className="text-amber-200">“{snapshot.modifiedTop[0].text.trim()}”</span>.
                  </>
                )}
              </p>
            )}
          </div>
        </>
      )}
    </PanelShell>
  );
}

export function ProbabilityInspector({
  snapshot,
  currentTop,
  onClose,
}: {
  snapshot: AttentionSnapshot | null;
  currentTop: TopTokenProb[];
  onClose: () => void;
}) {
  const [mode, setMode] = useState<"before" | "after">("after");
  const probs = snapshot ? (mode === "after" ? snapshot.modifiedTop : snapshot.originalTop) : currentTop;
  const max = Math.max(...probs.map((p) => p.prob), 1e-9);
  return (
    <PanelShell
      title="Next-token probabilities"
      subtitle={snapshot ? "Distribution for the token after the current text — before vs intervened." : "Distribution for the next token after the current text."}
      onClose={onClose}
    >
      {snapshot && <BeforeAfterToggle value={mode} onChange={setMode} />}
      {probs.length === 0 ? (
        <p className="py-6 text-center text-[13px] text-zinc-500">No prediction yet — generate a token first.</p>
      ) : (
        <div className="space-y-1.5">
          {probs.slice(0, 10).map((p, i) => {
            const isKeyTop = mode === "after" && snapshot && p.token_id === snapshot.modifiedTop[0]?.token_id;
            return (
              <div key={p.token_id} className="flex items-center gap-2 text-xs">
                <span className="w-4 shrink-0 text-right font-mono text-[10px] text-zinc-600">{i + 1}</span>
                <span className={cn("w-24 shrink-0 truncate font-mono text-[13px]", isKeyTop ? "text-amber-200" : "text-zinc-200")}>
                  {p.text.trim() || "∅"}
                </span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/[0.07]">
                  <div
                    className={cn(
                      "h-full rounded-full transition-all duration-300",
                      mode === "after" && snapshot ? "bg-gradient-to-r from-amber-500 to-amber-300" : "bg-gradient-to-r from-zinc-300 to-zinc-500"
                    )}
                    style={{ width: `${Math.max(1, (p.prob / max) * 100)}%` }}
                  />
                </div>
                <span className="w-16 shrink-0 text-right font-mono text-zinc-400">{(p.prob * 100).toFixed(2)}%</span>
              </div>
            );
          })}
        </div>
      )}
    </PanelShell>
  );
}
