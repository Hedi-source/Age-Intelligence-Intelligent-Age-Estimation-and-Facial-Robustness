"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { House, Info, ScanFace, UserRound } from "lucide-react";

const links = [
  { href: "/", label: "Home", icon: House },
  { href: "/prediction", label: "Prediction", icon: UserRound },
  { href: "/about", label: "About", icon: Info },
];

export function Navigation() {
  const pathname = usePathname();

  return (
    <aside className="sidebar">
      <Link className="brand" href="/" aria-label="AgeLens home">
        <span className="brand-icon"><ScanFace aria-hidden="true" /></span>
        <span><strong>AgeLens</strong><small>Predict Your Age</small></span>
      </Link>
      <nav className="navigation" aria-label="Main navigation">
        {links.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || (href !== "/" && pathname.startsWith(`${href}/`));
          return (
            <Link key={href} href={href} aria-current={active ? "page" : undefined}>
              <Icon aria-hidden="true" />
              <span>{label}</span>
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
