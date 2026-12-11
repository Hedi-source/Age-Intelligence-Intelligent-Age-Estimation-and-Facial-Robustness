"use client";

import { useEffect, useState } from "react";
import { Info } from "lucide-react";
import { isEnlargedLowResolution } from "./low-resolution";

export function LowResolutionNotice({ previewRef, source }) {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    setVisible(false);
    const image = previewRef.current?.querySelector("img");
    if (!source || !image) return;
    function measure() {
      const rect = image.getBoundingClientRect();
      setVisible(isEnlargedLowResolution(image.naturalWidth, image.naturalHeight, rect.width, rect.height));
    }
    const observer = new ResizeObserver(measure);
    observer.observe(image);
    image.addEventListener("load", measure);
    measure();
    return () => { observer.disconnect(); image.removeEventListener("load", measure); };
  }, [previewRef, source]);

  if (!visible) return null;
  return <aside className="result-notice low-resolution-notice" role="status" aria-live="polite">
    <Info aria-hidden="true" />
    <span><strong>Low-Resolution Image</strong>
      <span>This image has a low resolution and may appear blurry when enlarged. The preview uses your original photo without additional compression.</span>
    </span>
  </aside>;
}
