"use client";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";
import type { TokenInfo } from "@/lib/types";

export interface Highlight {
  queryIndex: number;
  keyIndex: number;
}

interface Props {
  tokens: TokenInfo[];
  highlight: Highlight | null;
  onTokenContextMenu: (e: React.MouseEvent, token: TokenInfo) => void;
}

/**
 * The generated text as one continuous passage. Prompt tokens are muted,
 * generated tokens bright. Right-clicking any token opens the intervention
 * popup (handled by the parent). When an intervention is active, the query
 * (sky) and key (amber) tokens are highlighted and joined by a thin curve.
 */
export default function TokenFlow({ tokens, highlight, onTokenContextMenu }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const tokenRefs = useRef(new Map<number, HTMLSpanElement>());
  const [line, setLine] = useState<{ w: number; h: number; d: string } | null>(null);
  const [newestIndex, setNewestIndex] = useState<number | null>(null);
  const prevLen = useRef(0);

  useEffect(() => {
    if (tokens.length > prevLen.current) setNewestIndex(tokens.length - 1);
    prevLen.current = tokens.length;
  }, [tokens.length]);

  useLayoutEffect(() => {
    const compute = () => {
      const container = containerRef.current;
      if (!container || !highlight) {
        setLine(null);
        return;
      }
      const qEl = tokenRefs.current.get(highlight.queryIndex);
      const kEl = tokenRefs.current.get(highlight.keyIndex);
      if (!qEl || !kEl || highlight.queryIndex === highlight.keyIndex) {
        setLine(null);
        return;
      }
      const cRect = container.getBoundingClientRect();
      const q = qEl.getBoundingClientRect();
      const k = kEl.getBoundingClientRect();
      const x1 = k.left + k.width / 2 - cRect.left;
      const y1 = k.bottom - cRect.top + 4;
      const x2 = q.left + q.width / 2 - cRect.left;
      const y2 = q.bottom - cRect.top + 4;
      const bend = Math.max(14, Math.abs(y2 - y1) * 0.5 + 10);
      const d =
        y1 === y2
          ? `M ${x1} ${y1} C ${x1} ${y1 + bend}, ${x2} ${y2 + bend}, ${x2} ${y2}`
          : `M ${x1} ${y1} C ${x1} ${y1 + bend * 0.4}, ${x2} ${y2 - bend * 0.4}, ${x2} ${y2}`;
      setLine({ w: cRect.width, h: cRect.height, d });
    };
    compute();
    const t = setTimeout(compute, 60);
    window.addEventListener("resize", compute);
    return () => {
      clearTimeout(t);
      window.removeEventListener("resize", compute);
    };
  }, [highlight, tokens]);

  return (
    <div ref={containerRef} className="relative" data-testid="token-flow">
      {line && (
        <svg
          className="pointer-events-none absolute left-0 top-0 z-0"
          width={line.w}
          height={line.h}
          viewBox={`0 0 ${line.w} ${line.h}`}
          aria-hidden="true"
        >
          <path d={line.d} fill="none" stroke="rgba(251,191,36,0.55)" strokeWidth="1" strokeDasharray="3 3" />
        </svg>
      )}
      <p className="relative z-10 whitespace-pre-wrap text-[26px] font-[450] leading-[1.75] tracking-[-0.01em] text-zinc-100 md:text-[30px]">
        {tokens.map((t) => {
          const isKey = highlight?.keyIndex === t.index;
          const isQuery = highlight?.queryIndex === t.index && !isKey;
          return (
            <span
              key={t.index}
              ref={(el) => {
                if (el) tokenRefs.current.set(t.index, el);
                else tokenRefs.current.delete(t.index);
              }}
              data-token-index={t.index}
              title={`Token #${t.index} · ${t.is_prompt ? "prompt" : "generated"} — right-click to intervene`}
              onContextMenu={(e) => onTokenContextMenu(e, t)}
              className={cn(
                "cursor-context-menu rounded-[4px] px-[1px] transition-colors duration-150 hover:bg-white/[0.09]",
                t.is_prompt ? "text-zinc-400" : "text-zinc-50",
                isKey && "bg-amber-400/20 text-amber-100 shadow-[inset_0_0_0_1px_rgba(251,191,36,0.45)]",
                isQuery && "bg-sky-400/15 text-sky-100 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.45)]",
                t.index === newestIndex && "animate-token-in"
              )}
            >
              {t.text}
            </span>
          );
        })}
      </p>
    </div>
  );
}
