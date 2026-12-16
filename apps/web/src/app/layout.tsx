import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CareBridge Live — Hospital-at-Home Command Console",
  description:
    "2026 Hospital-at-Home Multimodal Voice/Vision, Durable Temporal Pathways, Bi-Temporal Med-Rec, and SGLang/GRPO Distillation Console",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
