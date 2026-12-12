"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowRight, ArrowUp, BarChart3, Eye, Loader2, X } from "lucide-react";
import { api, GREEDY } from "@/lib/api";
import type { InterventionSpec, ModelInfo, TokenInfo, TopTokenProb } from "@/lib/types";
import BackendStatus from "@/components/BackendStatus";
import TokenFlow from "@/components/TokenFlow";
import InterventionPopup, { type InterventionDraft } from "@/components/InterventionPopup";
import { AttentionInspector, ProbabilityInspector, type AttentionSnapshot } from "@/components/Inspectors";
import { cn } from "@/lib/utils";

interface ActiveIntervention {
  layer: number;
  head: number;
  queryIndex: number;
  keyIndex: number;
  bias: number;
}

interface PopupState {
  keyIndex: number;
  queryIndex: number;
  x: number;
  y: number;
}

const EXAMPLES = ["The capital of France is", "Water is made of hydrogen and", "The quick brown fox"];

function specFrom(a: ActiveIntervention): InterventionSpec {
  return {
    layers: [a.layer],
    heads: [a.head],
    query_positions: [a.queryIndex],
    key_positions: [a.keyIndex],
    operation: "bias",
    bias: a.bias,
  };
}

export default function Page() {
  const [phase, setPhase] = useState<"landing" | "session">("landing");
  const [landingPrompt, setLandingPrompt] = useState("");
  const [tokens, setTokens] = useState<TokenInfo[]>([]);
  const [tokenIds, setTokenIds] = useState<number[]>([]);
  const [nextTop, setNextTop] = useState<TopTokenProb[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);

  const [popup, setPopup] = useState<PopupState | null>(null);
  const [applying, setApplying] = useState(false);
  const [popupError, setPopupError] = useState<string | null>(null);
  const [active, setActive] = useState<ActiveIntervention | null>(null);
  const [snapshot, setSnapshot] = useState<AttentionSnapshot | null>(null);
  const [panel, setPanel] = useState<"attention" | "probs" | null>(null);

  const busyRef = useRef(false);
  busyRef.current = busy;
  const stateRef = useRef({ tokenIds, active, phase, popup });
  stateRef.current = { tokenIds, active, phase, popup };

  useEffect(() => {
    api.modelInfo().then(setModelInfo).catch(() => setModelInfo(null));
  }, []);

  const nLayers = modelInfo?.n_layers ?? 12;
  const nHeads = modelInfo?.n_heads ?? 12;

  const applySnapshot = useCallback((res: Awaited<ReturnType<typeof api.intervene>>, seqTokens: TokenInfo[], a: ActiveIntervention) => {
    const orig = res.original_attention;
    const mod = res.modified_attention;
    if (!orig || !mod) return;
    setSnapshot({
      tokens: seqTokens,
      queryIndex: a.queryIndex,
      keyIndex: a.keyIndex,
      originalRow: orig[a.queryIndex] ?? [],
      modifiedRow: mod[a.queryIndex] ?? [],
      originalTop: res.original.next_token_top,
      modifiedTop: res.modified.next_token_top,
    });
  }, []);

  const startSession = useCallback(async (promptText: string) => {
    const text = promptText.trim();
    if (!text || busyRef.current) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.generate({ prompt: text, ...GREEDY, max_new_tokens: 0 });
      setTokens(res.prompt_tokens);
      setTokenIds(res.token_ids);
      setNextTop(res.next_token_top);
      setActive(null);
      setSnapshot(null);
      setPopup(null);
      setPhase("session");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not start session");
    } finally {
      setBusy(false);
    }
  }, []);

  const refreshSnapshot = useCallback(
    async (seqIds: number[], seqTokens: TokenInfo[], a: ActiveIntervention) => {
      try {
        const res = await api.intervene({ token_ids: seqIds, intervention: specFrom(a), ...GREEDY, max_new_tokens: 0 });
        applySnapshot(res, seqTokens, a);
      } catch {
        /* keep previous snapshot; generation itself already succeeded */
      }
    },
    [applySnapshot]
  );

  const generateNext = useCallback(async () => {
    const { tokenIds: seq, active: a, phase: ph } = stateRef.current;
    if (busyRef.current || ph !== "session" || seq.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.generate({
        token_ids: seq,
        ...GREEDY,
        max_new_tokens: 1,
        intervention: a ? specFrom(a) : null,
      });
      const next = res.generated_tokens[0];
      if (!next) throw new Error("Backend returned no token");
      const newTokens = [...tokensRef.current, next];
      setTokens(newTokens);
      setTokenIds(res.token_ids);
      setNextTop(res.next_token_top);
      if (a) void refreshSnapshot(res.token_ids, newTokens, a);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Generation failed");
    } finally {
      setBusy(false);
    }
  }, [refreshSnapshot]);

  const tokensRef = useRef(tokens);
  tokensRef.current = tokens;

  // Keyboard: → / Space generate one token outside form fields.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const typing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target?.isContentEditable;
      if (typing) return;
      if (e.key === "ArrowRight" || (e.key === " " && target === document.body)) {
        e.preventDefault();
        void generateNext();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [generateNext]);

  const openPopup = useCallback(
    (e: React.MouseEvent, token: TokenInfo) => {
      e.preventDefault();
      const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
      const W = 300;
      const H = 360;
      let x = Math.min(Math.max(8, rect.left), window.innerWidth - W - 8);
      let y = rect.bottom + 10;
      if (y + H > window.innerHeight - 8) y = Math.max(8, rect.top - H - 10);
      setPopupError(null);
      setPopup({ keyIndex: token.index, queryIndex: tokensRef.current.length - 1, x, y });
    },
    []
  );

  const applyIntervention = useCallback(
    async (draft: InterventionDraft) => {
      const a: ActiveIntervention = {
        layer: draft.layer,
        head: draft.head,
        queryIndex: draft.queryIndex,
        keyIndex: draft.keyIndex,
        bias: draft.bias,
      };
      setApplying(true);
      setPopupError(null);
      try {
        const res = await api.intervene({
          token_ids: stateRef.current.tokenIds,
          intervention: specFrom(a),
          ...GREEDY,
          max_new_tokens: 0,
        });
        applySnapshot(res, tokensRef.current, a);
        setActive(a);
        setPopup(null);
        setPanel("attention");
      } catch (e) {
        setPopupError(e instanceof Error ? e.message : "Could not apply intervention");
      } finally {
        setApplying(false);
      }
    },
    [applySnapshot]
  );

  const resetIntervention = useCallback(async () => {
    setActive(null);
    setSnapshot(null);
    setPanel(null);
    try {
      const res = await api.generate({ token_ids: stateRef.current.tokenIds, ...GREEDY, max_new_tokens: 0 });
      setNextTop(res.next_token_top);
    } catch {
      /* distribution refresh is best-effort */
    }
  }, []);

  const resetSession = useCallback(() => {
    setPhase("landing");
    setTokens([]);
    setTokenIds([]);
    setNextTop([]);
    setActive(null);
    setSnapshot(null);
    setPopup(null);
    setPanel(null);
    setError(null);
  }, []);

  const errorBanner = error && (
    <div
      role="alert"
      className="animate-popup-in fixed left-1/2 top-5 z-[60] w-[min(560px,calc(100vw-2rem))] -translate-x-1/2 rounded-xl border border-red-400/30 bg-[#1a1214]/97 px-4 py-3 text-center text-[13px] leading-relaxed text-red-200 shadow-2xl backdrop-blur"
    >
      {error}
    </div>
  );

  if (phase === "landing") {
    return (
      <main className="relative flex min-h-screen flex-col bg-[#090909]">
        {errorBanner}
        <div className="flex flex-1 items-center justify-center px-6">
          <form
            className="animate-fade-up w-full max-w-xl"
            onSubmit={(e) => {
              e.preventDefault();
              void startSession(landingPrompt);
            }}
          >
            <div className="text-center">
              <div className="mx-auto mb-5 flex h-11 w-11 items-center justify-center rounded-2xl border border-white/12 bg-white/[0.04] text-lg font-semibold text-zinc-100">
                A
              </div>
              <h1 className="text-[22px] font-semibold tracking-tight text-zinc-50">AttentionLab</h1>
              <p className="mt-2 text-sm leading-relaxed text-zinc-500">
                Explore how attention shapes what language models generate.
              </p>
            </div>

            <div className="mt-8 flex h-13 items-center gap-2 rounded-2xl border border-white/12 bg-white/[0.03] px-4 py-2 transition-colors focus-within:border-white/35 hover:border-white/20">
              <input
                autoFocus
                value={landingPrompt}
                onChange={(e) => setLandingPrompt(e.target.value)}
                placeholder="Enter a prompt to begin..."
                aria-label="Prompt"
                className="h-full flex-1 bg-transparent text-[15px] text-zinc-50 outline-none placeholder:text-zinc-600"
              />
              <button
                type="submit"
                disabled={busy || !landingPrompt.trim()}
                aria-label="Start generation"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-zinc-100 text-black transition-all hover:bg-white disabled:cursor-not-allowed disabled:opacity-25"
              >
                {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
              </button>
            </div>
            <div className="mt-4 flex flex-wrap items-center justify-center gap-x-2 gap-y-1 text-xs text-zinc-600">
              {EXAMPLES.map((ex, i) => (
                <span key={ex} className="inline-flex items-center gap-2">
                  {i > 0 && <span aria-hidden>·</span>}
                  <button
                    type="button"
                    onClick={() => {
                      setLandingPrompt(ex);
                      void startSession(ex);
                    }}
                    className="transition-colors hover:text-zinc-300"
                  >
                    {ex}
                  </button>
                </span>
              ))}
            </div>
            <p className="mt-8 text-center text-[11px] leading-relaxed text-zinc-700">
              Right-click any generated token to change where it attends — then generate the next token and compare predictions.
            </p>
          </form>
        </div>
        <footer className="flex items-center justify-between px-5 pb-5">
          <BackendStatus />
          <span className="hidden text-[11px] text-zinc-700 sm:block">Pythia-160m · TransformerLens</span>
        </footer>
      </main>
    );
  }

  return (
    <main className="relative flex min-h-screen flex-col bg-[#090909]">
      {errorBanner}
      <button
        type="button"
        onClick={resetSession}
        title="Start over"
        className="absolute left-1/2 top-5 z-10 -translate-x-1/2 text-sm font-medium tracking-tight text-zinc-500 transition-colors hover:text-zinc-200"
      >
        Attention<span className="text-zinc-300">Lab</span>
      </button>

      <div className="flex flex-1 items-center justify-center px-6 py-24">
        <div className="w-full max-w-3xl">
          {active && (
            <div className="animate-popup-in mb-6 flex justify-center">
              <div className="inline-flex items-center gap-2.5 rounded-full border border-amber-400/30 bg-amber-400/[0.08] py-1.5 pl-3.5 pr-2 text-xs text-amber-100">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-300" />
                <span>
                  Intervention active · L{active.layer} H{active.head} · #{active.queryIndex} “
                  {tokens[active.queryIndex]?.text.trim()}” → #{active.keyIndex} “
                  {tokens[active.keyIndex]?.text.trim()}” · {active.bias > 0 ? `+${active.bias}` : active.bias}
                </span>
                <button
                  type="button"
                  onClick={() => void resetIntervention()}
                  aria-label="Reset intervention"
                  title="Reset intervention"
                  className="ml-1 rounded-full p-1 text-amber-200/70 transition-colors hover:bg-amber-400/20 hover:text-amber-100"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          <TokenFlow
            tokens={tokens}
            highlight={active ? { queryIndex: active.queryIndex, keyIndex: active.keyIndex } : null}
            onTokenContextMenu={openPopup}
          />

          <div className="mt-12 flex flex-col items-center gap-3">
            <button
              type="button"
              onClick={() => void generateNext()}
              disabled={busy}
              className={cn(
                "inline-flex h-10 items-center gap-2 rounded-full border px-5 text-sm transition-all active:scale-[0.98]",
                active
                  ? "border-amber-400/40 bg-amber-400/[0.08] text-amber-100 hover:bg-amber-400/[0.14]"
                  : "border-white/12 bg-white/[0.03] text-zinc-200 hover:border-white/30 hover:bg-white/[0.07]",
                busy && "cursor-wait opacity-60"
              )}
            >
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowRight className="h-4 w-4" />}
              {busy ? "Generating…" : "Generate next token"}
              <kbd className="ml-1 hidden rounded border border-white/15 bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10px] text-zinc-500 sm:inline">
                →
              </kbd>
            </button>
            <p className="text-[11px] text-zinc-600">
              {active
                ? "Generating with the intervention active — it stays pinned to the highlighted query token until reset."
                : "Right-click any token to change where it attends."}
            </p>
          </div>
        </div>
      </div>

      {popup && (
        <InterventionPopup
          tokens={tokens}
          keyIndex={popup.keyIndex}
          initialQueryIndex={popup.queryIndex}
          nLayers={nLayers}
          nHeads={nHeads}
          initialLayer={active?.layer ?? 0}
          initialHead={active?.head ?? 0}
          initialBias={active?.bias ?? 10}
          position={{ x: popup.x, y: popup.y }}
          applying={applying}
          error={popupError}
          onApply={(d) => void applyIntervention(d)}
          onClose={() => setPopup(null)}
        />
      )}

      {panel === "attention" && <AttentionInspector snapshot={snapshot} onClose={() => setPanel(null)} />}
      {panel === "probs" && <ProbabilityInspector snapshot={snapshot} currentTop={nextTop} onClose={() => setPanel(null)} />}

      <footer className="pointer-events-none fixed inset-x-0 bottom-0 z-30 flex items-end justify-between px-5 pb-5">
        <div className="pointer-events-auto">
          <BackendStatus />
        </div>
        <div className="pointer-events-auto flex gap-2">
          <button
            type="button"
            onClick={() => setPanel(panel === "attention" ? null : "attention")}
            aria-label="Attention inspector"
            title="Attention distribution"
            className={cn(
              "flex h-10 w-10 items-center justify-center rounded-full border backdrop-blur transition-colors",
              panel === "attention"
                ? "border-amber-400/50 bg-amber-400/15 text-amber-200"
                : "border-white/12 bg-white/[0.03] text-zinc-400 hover:border-white/30 hover:text-zinc-100"
            )}
          >
            <Eye className="h-[18px] w-[18px]" />
          </button>
          <button
            type="button"
            onClick={() => setPanel(panel === "probs" ? null : "probs")}
            aria-label="Probability inspector"
            title="Next-token probabilities"
            className={cn(
              "flex h-10 w-10 items-center justify-center rounded-full border backdrop-blur transition-colors",
              panel === "probs"
                ? "border-sky-400/50 bg-sky-400/15 text-sky-200"
                : "border-white/12 bg-white/[0.03] text-zinc-400 hover:border-white/30 hover:text-zinc-100"
            )}
          >
            <BarChart3 className="h-[18px] w-[18px]" />
          </button>
        </div>
      </footer>
    </main>
  );
}
