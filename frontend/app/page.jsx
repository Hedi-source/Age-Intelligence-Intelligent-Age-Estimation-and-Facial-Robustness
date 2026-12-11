import { BadgeCheck } from "lucide-react";
import { JourneyForm } from "./journey-form";
import { MoonPortrait } from "./moon-portrait";
import { WaveCanvas } from "./waves";
import "./moon-home.css";

export default function Home() {
  return (
    <section className="moon-home screen" aria-labelledby="home-title">
      <WaveCanvas home />
      <div className="moon-waves" aria-hidden="true" />
      <div className="moon-copy">
        <h1 id="home-title">
          <span className="moon-welcome">Welcome to</span>
          <span className="moon-title">Age<span>Lens</span></span>
        </h1>
        <p className="moon-summary">Discover your age from a photo or live camera.</p>
        <div className="moon-feature"><BadgeCheck aria-hidden="true" /> AI-Powered Age Estimation</div>
        <JourneyForm />
      </div>
      <MoonPortrait />
    </section>
  );
}
