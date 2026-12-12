import { describe, expect, it, vi, afterEach } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { api, ApiError, GREEDY } from "@/lib/api";
import InterventionPopup from "@/components/InterventionPopup";
import TokenFlow from "@/components/TokenFlow";
import { AttentionInspector } from "@/components/Inspectors";
import type { TokenInfo } from "@/lib/types";

afterEach(() => vi.restoreAllMocks());

const TOKENS: TokenInfo[] = [
  { index: 0, token_id: 510, text: "The", is_prompt: true },
  { index: 1, token_id: 5347, text: " capital", is_prompt: true },
  { index: 2, token_id: 6181, text: " France", is_prompt: true },
  { index: 3, token_id: 310, text: " is", is_prompt: true },
  { index: 4, token_id: 4441, text: " Paris", is_prompt: false },
];

describe("api client", () => {
  it("surfaces a clear message when the backend is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    await expect(api.health()).rejects.toBeInstanceOf(ApiError);
    await expect(api.health()).rejects.toThrow(/Cannot reach the AttentionLab backend/);
  });

  it("generate sends exact token_ids with max_new_tokens 0 snapshot", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ token_ids: [1, 2], generated_tokens: [] }),
    });
    vi.stubGlobal("fetch", fetchMock);
    const res = await api.generate({ token_ids: [1, 2], ...GREEDY, max_new_tokens: 0 });
    expect(res.token_ids).toEqual([1, 2]);
    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body.token_ids).toEqual([1, 2]);
    expect(body.max_new_tokens).toBe(0);
  });

  it("maps HTTP 503 to a model-unavailable message", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: false,
      status: 503,
      json: async () => ({ detail: "Model backend unavailable: boom" }),
    }));
    await expect(api.modelInfo()).rejects.toThrow(/Model backend unavailable/);
  });
});

describe("TokenFlow", () => {
  it("right-clicking a token opens intervention for that key token", () => {
    const onCtx = vi.fn();
    render(<TokenFlow tokens={TOKENS} highlight={null} onTokenContextMenu={onCtx} />);
    const span = document.querySelector('[data-token-index="0"]');
    expect(span).not.toBeNull();
    fireEvent.contextMenu(span!);
    expect(onCtx).toHaveBeenCalledTimes(1);
    expect(onCtx.mock.calls[0][1]).toMatchObject({ index: 0, text: "The" });
  });

  it("highlights query and key tokens differently when intervention is active", () => {
    render(<TokenFlow tokens={TOKENS} highlight={{ queryIndex: 4, keyIndex: 0 }} onTokenContextMenu={() => {}} />);
    const key = document.querySelector('[data-token-index="0"]')!;
    const query = document.querySelector('[data-token-index="4"]')!;
    expect(key.className).toContain("amber");
    expect(query.className).toContain("sky");
  });
});

describe("InterventionPopup", () => {
  it("defaults query to final token, key is right-clicked token, causal rule enforced", () => {
    render(
      <InterventionPopup
        tokens={TOKENS}
        keyIndex={2}
        initialQueryIndex={1}
        nLayers={12}
        nHeads={12}
        initialLayer={0}
        initialHead={5}
        initialBias={15}
        position={{ x: 10, y: 10 }}
        applying={false}
        error={null}
        onApply={() => {}}
        onClose={() => {}}
      />
    );
    expect(screen.getByText(/INTERVENE ON ATTENTION/i)).toBeInTheDocument();
    expect(screen.getAllByText(/France/).length).toBeGreaterThan(0);
    // key #2 after query #1 is not causal → apply disabled with explanation
    expect(screen.getByText(/Not causal/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Apply intervention/i })).toBeDisabled();
    // choosing a causal query enables apply
    fireEvent.change(screen.getByLabelText(/Query token/i), { target: { value: "4" } });
    expect(screen.getByRole("button", { name: /Apply intervention/i })).not.toBeDisabled();
  });
});

describe("AttentionInspector", () => {
  it("shows before/after attention rows from a real snapshot shape", () => {
    render(
      <AttentionInspector
        onClose={() => {}}
        snapshot={{
          tokens: TOKENS,
          queryIndex: 4,
          keyIndex: 0,
          originalRow: [0.01, 0.02, 0.03, 0.04, 0.9],
          modifiedRow: [0.8, 0.05, 0.05, 0.05, 0.05],
          originalTop: [{ token_id: 1, text: " in", prob: 0.5 }],
          modifiedTop: [{ token_id: 2, text: " capital", prob: 0.4 }],
        }}
      />
    );
    // default mode = after: key token row shows intervened weight
    expect(screen.getByText("0.800")).toBeInTheDocument();
    // next-word prediction shown alongside attention, in both cases
    expect(screen.getByText(/Next word prediction/i)).toBeInTheDocument();
    expect(screen.getAllByText(/capital/).length).toBeGreaterThan(0);
    expect(screen.getByText(/Top prediction flipped/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /before/i }));
    expect(screen.getByText("0.010")).toBeInTheDocument();
  });
});
