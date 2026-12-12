"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { Health } from "@/lib/types";
import { cn } from "@/lib/utils";

export default function BackendStatus() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const h = await api.health();
        if (!alive) return;
        setHealth(h);
        setError(null);
      } catch (e) {
        if (!alive) return;
        setError(e instanceof Error ? e.message : "Backend unreachable");
      }
    };
    load();
    const id = setInterval(load, 15000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  if (error)
    return (
      <span className="inline-flex items-center gap-2 text-xs text-red-300/90" title={error}>
        <span className="h-1.5 w-1.5 rounded-full bg-red-400" /> Backend offline
      </span>
    );
  if (!health)
    return (
      <span className="inline-flex items-center gap-2 text-xs text-zinc-500">
        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-zinc-500" /> Connecting…
      </span>
    );
  return (
    <span
      className="inline-flex items-center gap-2 text-xs text-zinc-500"
      title={`Model: ${health.model_name} · device: ${health.device}`}
    >
      <span className={cn("h-1.5 w-1.5 rounded-full", health.model_loaded ? "bg-emerald-400" : "bg-amber-400")} />
      {health.model_loaded ? "Model loaded" : "Backend up — model loads on first use"} ·{" "}
      <span className="font-mono text-zinc-400">{health.model_name.split("/").pop()}</span> · {health.device}
    </span>
  );
}
