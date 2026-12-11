"use client";

import { useRef } from "react";
import { useRouter } from "next/navigation";
import { storePhoto } from "./pending-photo";

export function PhotoEntry({ children }) {
  const input = useRef(null);
  const router = useRouter();

  function openPhoto(event) {
    const [file] = event.target.files;
    if (!file) return;
    storePhoto(file);
    event.target.value = "";
    router.push("/prediction/photo");
  }

  return (
    <>
      <input ref={input} type="file" accept="image/*" hidden onChange={openPhoto} />
      <button className="button button-primary" onClick={() => input.current.click()} type="button">Select Photo {children}</button>
    </>
  );
}
