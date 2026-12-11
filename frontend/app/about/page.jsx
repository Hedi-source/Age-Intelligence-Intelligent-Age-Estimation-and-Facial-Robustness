import Image from "next/image";
import Link from "next/link";
import { CircleX, LockKeyhole, ScanFace, ShieldCheck, Zap } from "lucide-react";

export const metadata = { title: "About" };

const features = [
  { title: "AI Age Estimation", description: "Estimate approximate age from facial images using MiVOLO v2.", icon: ShieldCheck },
  { title: "Camera-Based Estimation", description: "Capture an image with your camera for single-frame age estimation.", icon: Zap },
  { title: "Privacy Focused", description: "Images are processed by the configured Python backend; the current app does not save uploads. Deployment logging and temporary storage may differ.", icon: LockKeyhole, className: "privacy" },
  { title: "Easy to Use", description: "Upload a photo or use your camera to explore AI-powered age estimation.", icon: ScanFace },
];

export default function About() {
  return (
    <section className="about screen" aria-labelledby="about-title">
      <div className="about-art" aria-hidden="true"><Image src="/face-mesh.webp" alt="" fill unoptimized loading="eager" /></div>
      <Link className="close-button" href="/" aria-label="Close about page"><CircleX aria-hidden="true" /></Link>
      <div className="about-content">
        <header>
          <h1 id="about-title">About AgeLens</h1>
          <p>More than just a number.</p>
        </header>
        <div className="about-description">
          <p>AgeLens is an AI-powered facial age estimation research demo developed for iWISE 2026 — Challenge 7: Age Intelligence.</p>
          <p>Powered by MiVOLO v2, it estimates approximate age from facial images and provides age-group predictions and calibrated uncertainty intervals. For multiple faces, the largest detected face is selected. MobileNetV2 + CORAL is retained as an optional baseline and explicitly selected backup.</p>
          <p>Explore the scientific evidence and limitations to understand the model&apos;s evaluation results, uncertainty, and responsible use.</p>
        </div>
        <details className="about-science">
          <summary>Scientific evidence and limitations</summary>
          <p>AgeDB Primary: 362 images from 362 identities, with 359 successful predictions. MAE was 5.68 years on successful predictions; age-group accuracy was 75.14% across all 362 inputs. All 10 teenage images were assigned to the young-adult group.</p>
          <p>Supplementary: 10,212 images of the same 362 people, including the Primary images; these are not independent identity cohorts. There were 10,173 successful predictions. Image MAE was 5.51 years and identity-macro MAE was 5.64 years.</p>
          <p>The 80% and 90% interval targets are population targets, not personal confidence. Observed all-input coverage was 81.22% and 88.67% in Primary, and 82.75% and 89.39% in Supplementary. Mean interval widths were about 18.88 and 23.08 years in Primary. Coverage on arbitrary uploads, individual age groups and webcam conditions is not established.</p>
          <p>The 120-image natural-conditions audit was exploratory, with one blinded reviewer: 65 images in the initial session and 55 in an authorized extension. It does not prove robustness under every real-world condition. Small groups and age/condition differences limit interpretation; the lighting association is not a causal result.</p>
          <p>MiVOLO weights are noncommercial (CC BY-NC 4.0); upstream code is Apache-2.0. Possible identity overlap with pretraining data is unknown, so fully unseen-person performance is not established. Age is approximate; this Demo is not suitable for identity, eligibility or other consequential decisions.</p>
          <p>Source: the project README and its linked, verified scientific reports. Images are processed by the configured Python backend and are not saved by the application; operating-system multipart spooling may occur.</p>
        </details>
        <div className="feature-grid">
          {features.map(({ title, description, icon: Icon, className = "" }) => (
            <article className={`feature-card ${className}`} key={title}>
              <Icon aria-hidden="true" />
              <div><h2>{title}</h2><p>{description}</p></div>
            </article>
          ))}
        </div>
        <p className="about-motto">Discover. Explore. Know.</p>
      </div>
    </section>
  );
}
