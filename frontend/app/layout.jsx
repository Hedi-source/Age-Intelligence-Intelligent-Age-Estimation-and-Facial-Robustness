import "@fontsource-variable/inter";
import "./styles.css";
import { Navigation } from "./navigation";
import { Waves } from "./waves";

export const metadata = {
  title: { default: "AgeLens", template: "%s · AgeLens" },
  description: "Discover your estimated age from a photo or live camera.",
  icons: { icon: { url: "/moon-waves.png", type: "image/png" } },
};

export const viewport = { viewportFit: "cover", themeColor: "#1c1d1a", colorScheme: "dark" };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <div className="app-shell">
          <Navigation />
          <main className="stage" id="main-content">{children}</main>
          <Waves />
        </div>
      </body>
    </html>
  );
}
