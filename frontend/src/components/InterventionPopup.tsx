"use client";
import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { cn } from "@/lib/utils";
import type { TokenInfo } from "@/lib/types";

export interface InterventionDraft {
  layer: number;
  head: number;
  queryIndex: number;
  keyIndex: number;
  bias: number;
}

interface Props {
  tokens: TokenInfo[];
  keyIndex: number;
  initialQueryIndex: number;
  nLayers: number;
  nHeads: number;
  initialLayer: number;
  initialHead: number;
  initialBias: number;
  position: { x: number; y: number };
  applying: boolean;
  error: string | null;
  onApply: (draft: InterventionDraft) => void;
  onClose: () => void;
}

const selectCls =
  "h-8 w-full rounded-md border border-white/10 bg-white/[0.04] px-2 text-[13px] text-zinc-100 outline-none transition-colors hover:border-white/20 focus:border-amber-400/60";

export default function InterventionPopup({
  tokens,
  keyIndex,
  initialQueryIndex,
  nLayers,
  nHeads,
  initialLayer,
  initialHead,
  initialBias,
  position,
  applying,
  error,
  onApply,
  onClose,
}: Props) {
  const [layer, setLayer] = useState(initialLayer);
  const [head, setHead] = useState(initialHead);
  const [bias, setBias] = useState(initialBias);
  const [queryIndex, setQueryIndex] = useState(initialQueryIndex);
  const ref = useRef<HTMLDivElement>(null);

  const causalOk = keyIndex <= queryIndex;
  const queryToken = tokens[queryIndex];
  const keyToken = tokens[keyIndex];

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  return (
    <div
      ref={ref}
      role="dialog"
      aria-label="Intervene on attention"
      data-testid="intervention-popup"
      className="animate-popup-in fixed z-50 w-[300px] max-w-[calc(100vw-1rem)] rounded-2xl border border-white/12 bg-[#111113]/97 p-4 shadow-[0_24px_60px_-12px_rgba(0,0,0,0.85)] backdrop-blur"
      style={{ left: position.x, top: position.y }}
    >
      <div className="mb-3 flex items-start justify-between gap-2">
        <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-amber-300/90">
          Intervene on attention
        </p>
        <button
          type="button"
          onClick={onClose}
          aria-label="Cancel"
          className="-mr-1 -mt-1 rounded-md p-1 text-zinc-500 transition-colors hover:bg-white/[0.07] hover:text-zinc-200"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="space-y-3 text-[13px]">
        <div>
          <p className="mb-1 text-zinc-500">
            Key token <span className="text-zinc-600">(attended to)</span>
          </p>
          <p className="font-medium text-amber-200">
            <span className="mr-1.5 font-mono text-[11px] text-amber-200/60">#{keyIndex}</span>
            “{keyToken?.text.trim() || "∅"}”
          </p>
        </div>

        <div>
          <label htmlFor="query-token" className="mb-1 block text-zinc-500">
            Query token <span className="text-zinc-600">(who attends)</span>
          </label>
          <select
            id="query-token"
            className={selectCls}
            value={queryIndex}
            onChange={(e) => setQueryIndex(Number(e.target.value))}
          >
            {tokens.map((t) => (
              <option key={t.index} value={t.index}>
                #{t.index} “{t.text.trim() || "∅"}”
              </option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label htmlFor="int-layer" className="mb-1 block text-zinc-500">Layer</label>
            <select id="int-layer" className={selectCls} value={layer} onChange={(e) => setLayer(Number(e.target.value))}>
              {Array.from({ length: nLayers }, (_, i) => (
                <option key={i} value={i}>Layer {i}</option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="int-head" className="mb-1 block text-zinc-500">Head</label>
            <select id="int-head" className={selectCls} value={head} onChange={(e) => setHead(Number(e.target.value))}>
              {Array.from({ length: nHeads }, (_, i) => (
                <option key={i} value={i}>Head {i}</option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <div className="mb-1 flex items-baseline justify-between">
            <label htmlFor="int-bias" className="text-zinc-500">Attention bias</label>
            <span className="font-mono text-[13px] text-zinc-100">
              {bias > 0 ? `+${bias}` : bias}{" "}
              <span className="text-[11px] text-zinc-500">
                {bias > 0 ? "· attends more" : bias < 0 ? "· attends less" : "· none"}
              </span>
            </span>
          </div>
          <Slider
            id="int-bias"
            value={[bias]}
            min={-15}
            max={15}
            step={0.5}
            onValueChange={(v) => setBias(v[0])}
            aria-label="Attention bias"
          />
          <div className="flex justify-between text-[10px] text-zinc-600">
            <span>-15</span>
            <span>0</span>
            <span>+15</span>
          </div>
        </div>

        {!causalOk && (
          <p className="rounded-lg border border-red-400/25 bg-red-400/[0.08] px-2.5 py-2 text-xs leading-relaxed text-red-200">
            Not causal: the key token comes after the query token. Pick a query at or after #{keyIndex}.
          </p>
        )}
        {error && <p className="text-xs leading-relaxed text-red-300">{error}</p>}
        {causalOk && queryToken && (
          <p className="text-xs leading-relaxed text-zinc-500">
            #{queryIndex} “{queryToken.text.trim()}” will attend {bias >= 0 ? "more" : "less"} to #{keyIndex} “
            {keyToken?.text.trim()}” in layer {layer}, head {head} — in the real forward pass.
          </p>
        )}
      </div>

      <div className="mt-4 flex gap-2">
        <button
          type="button"
          onClick={onClose}
          className={cn(
            "h-9 flex-1 rounded-lg border border-white/12 text-sm text-zinc-300 transition-colors",
            "hover:bg-white/[0.06] hover:text-white"
          )}
        >
          Cancel
        </button>
        <button
          type="button"
          disabled={!causalOk || applying}
          onClick={() => onApply({ layer, head, queryIndex, keyIndex, bias })}
          className="h-9 flex-1 rounded-lg bg-amber-400 text-sm font-medium text-black transition-all hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {applying ? "Applying…" : "Apply intervention"}
        </button>
      </div>
    </div>
  );
}
