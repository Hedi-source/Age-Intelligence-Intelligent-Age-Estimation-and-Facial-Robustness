"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, UserRound } from "lucide-react";

export function JourneyForm() {
  const router = useRouter();
  const [nickname, setNickname] = useState("");

  useEffect(() => {
    setNickname(sessionStorage.getItem("agelens-nickname") ?? "");
  }, []);

  function startJourney(event) {
    event.preventDefault();
    sessionStorage.setItem("agelens-nickname", nickname.trim());
    router.push("/prediction");
  }

  return (
    <form className="journey-form" onSubmit={startJourney}>
      <label className="nickname-field">
        <UserRound aria-hidden="true" />
        <input aria-label="Nickname" name="nickname" autoComplete="nickname" maxLength={40}
          value={nickname} onChange={(event) => setNickname(event.target.value)} placeholder="Enter your nickname..." />
      </label>
      <button className="button button-primary" type="submit">Start Journey <ArrowRight aria-hidden="true" /></button>
    </form>
  );
}
