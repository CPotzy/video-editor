import type { Metadata } from "next";
import { Inter } from "next/font/google";
import { Film } from "lucide-react";
import "./globals.css";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Reels Pipeline",
  description: "Turn long-form video into short-form reels automatically",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={inter.className}>
      <body className="min-h-screen">
        <header className="border-b border-[var(--color-border)] bg-[var(--color-surface)]">
          <div className="mx-auto flex max-w-6xl items-center gap-3 px-6 py-4">
            <Film className="h-6 w-6 text-[var(--color-accent)]" />
            <a href="/" className="text-lg font-semibold tracking-tight">
              Reels Pipeline
            </a>
          </div>
        </header>
        <main className="mx-auto max-w-6xl px-6 py-10">{children}</main>
      </body>
    </html>
  );
}
