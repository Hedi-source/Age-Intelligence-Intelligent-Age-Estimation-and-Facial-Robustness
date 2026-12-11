import Image from "next/image";

export function MoonPortrait() {
  return (
    <div className="moon-art" aria-hidden="true">
      <div className="moon-disc" />
      <div className="moon-outline" />
      <div className="moon-photo"><Image src="/portrait-navy-cutout.webp" alt="" fill preload unoptimized /></div>
    </div>
  );
}
