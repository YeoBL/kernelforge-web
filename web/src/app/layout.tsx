import type { Metadata } from "next";
import "katex/dist/katex.min.css";
import "./globals.css";
import AuthProvider from "./AuthProvider";

export const metadata: Metadata = {
  title: "KernelForge",
  description: "Learn PyTorch and GPU kernels by implementing them",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="h-full flex flex-col overflow-hidden"><AuthProvider>{children}</AuthProvider></body>
    </html>
  );
}
