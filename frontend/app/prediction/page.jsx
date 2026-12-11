import Link from "next/link";
import Image from "next/image";
import { ArrowRight, Camera } from "lucide-react";
import { PhotoEntry } from "./photo-entry";

export const metadata = { title: "Prediction" };

const galleryPhotos = ["/portrait.webp", "/gallery-young.webp", "/gallery-silver.webp"];
const galleryStrip = [galleryPhotos.at(-1), ...galleryPhotos, ...galleryPhotos.slice(0, 2)];

export default function Prediction() {
  return (
    <section className="mode-screen screen" aria-labelledby="mode-title">
      <header className="mode-header">
        <h1 id="mode-title">Choose Your Detection Mode</h1>
        <p>Select how you want to detect age</p>
      </header>
      <div className="mode-grid">
        <article className="mode-card photo-card">
          <div className="mode-art photo-art" aria-hidden="true">
            <span className="photo-orbit" />
            <div className="gallery-window">
              <div className="gallery-track">
                {galleryStrip.map((src, index) => (
                  <span className="gallery-card" key={`${src}-${index}`}>
                    <span className="gallery-image">
                      <Image src={src} alt="" fill unoptimized loading="eager" />
                    </span>
                  </span>
                ))}
              </div>
            </div>
          </div>
          <h2>Detect from Photo</h2>
          <p>Upload or take a photo <br />from your device</p>
          <PhotoEntry><ArrowRight aria-hidden="true" /></PhotoEntry>
        </article>
        <article className="mode-card camera-card">
          <div className="mode-art lens-art" aria-hidden="true">
            <span className="lens">
              {Array.from({ length: 8 }, (_, index) => (
                <span className="lens-barrel" key={index} style={{ "--layer": index + 1 }} />
              ))}
              <span className="lens-rim" />
              <span className="lens-optics" />
              <span className="lens-glass" />
            </span>
          </div>
          <h2>Live Camera</h2>
          <p>Use your camera for <br />real-time detection</p>
          <Link className="button button-primary" href="/prediction/camera">Open Camera <Camera aria-hidden="true" /></Link>
        </article>
      </div>
    </section>
  );
}
