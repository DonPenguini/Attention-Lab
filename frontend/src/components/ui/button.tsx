import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center whitespace-nowrap rounded-lg text-sm font-medium transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60 focus-visible:ring-offset-2 focus-visible:ring-offset-zinc-950 disabled:pointer-events-none disabled:opacity-45 active:scale-[0.98]",
  {
    variants: {
      variant: {
        default: "bg-blue-600 text-white shadow-[0_8px_20px_-8px_rgba(59,130,246,0.7)] hover:bg-blue-500 hover:shadow-glow",
        secondary: "border border-white/10 bg-white/[0.06] text-zinc-100 shadow-sm backdrop-blur hover:bg-white/[0.1] hover:border-white/20",
        ghost: "text-zinc-300 hover:bg-white/[0.06] hover:text-white",
        outline: "border border-white/12 bg-transparent text-zinc-200 hover:bg-white/[0.06] hover:border-white/25",
      },
      size: { default: "h-10 px-4 py-2", sm: "h-8 rounded-md px-3 text-xs", lg: "h-11 rounded-lg px-6 text-[15px]" },
    },
    defaultVariants: { variant: "default", size: "default" },
  }
);

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, ...props }, ref) => (
    <button ref={ref} className={cn(buttonVariants({ variant, size }), className)} {...props} />
  )
);
Button.displayName = "Button";
export { buttonVariants };
