import * as React from "react";
import * as LabelPrimitive from "@radix-ui/react-label";
import { cn } from "@/lib/utils";

export const Label = React.forwardRef<
  React.ElementRef<typeof LabelPrimitive.Root>,
  React.ComponentPropsWithoutRef<typeof LabelPrimitive.Root>
>(({ className, ...props }, ref) => (
  <LabelPrimitive.Root ref={ref} className={cn("text-[13px] font-medium text-zinc-300", className)} {...props} />
));
Label.displayName = "Label";

export function Badge({ className, children }: { className?: string; children: React.ReactNode }) {
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.06] px-2.5 py-0.5 text-[11px] font-medium text-zinc-200", className)}>
      {children}
    </span>
  );
}

const fieldBase =
  "w-full rounded-lg border border-white/10 bg-white/[0.03] text-sm text-zinc-50 placeholder:text-zinc-500 shadow-[inset_0_1px_2px_rgba(0,0,0,0.35)] transition-colors hover:border-white/20 focus:border-blue-500/70 focus:outline-none focus:ring-2 focus:ring-blue-500/30";
export const selectClass = `${fieldBase} h-10 px-2.5`;
export const inputClass = `${fieldBase} h-10 px-3`;
export const textareaClass = `${fieldBase} px-3.5 py-3 leading-relaxed`;
