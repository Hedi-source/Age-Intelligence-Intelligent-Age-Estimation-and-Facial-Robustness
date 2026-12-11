"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, Camera, Download, ImageIcon, RotateCw } from "lucide-react";
import { ScanFrame } from "../scan-frame";
import { estimateAge } from "./age-estimation";
import { createFrame, previewOf, readPhoto, releasePhoto } from "./frames";
import { takePhoto } from "./pending-photo";
import { saveResult } from "./save-result";
import { ResultDetails, ResultNotice } from "./result-details";
import { ConditionReport } from "./condition-report";
import { faceAtPoint, nextFace } from "./face-selection";
import { LowResolutionNotice } from "./low-resolution-notice";

const cameraErrors = {
  NotAllowedError: "Camera access is blocked. Allow it in your browser.",
  NotFoundError: "No camera was found. Connect a camera and try again.",
  NotReadableError: "The camera is in use or unavailable. Close other apps using it and try again.",
};

function FaceBox({ box, frame }) {
  if (!box) return null;
  const padding = 0.13;
  const left = Math.max(0, box.x - box.width * padding);
  const top = Math.max(0, box.y - box.height * padding);
  const right = Math.min(frame.width, box.x + box.width * (1 + padding));
  const bottom = Math.min(frame.height, box.y + box.height * (1 + padding));
  return <ScanFrame style={{
    left: `${100 * left / frame.width}%`, top: `${100 * top / frame.height}%`,
    width: `${100 * (right - left) / frame.width}%`, height: `${100 * (bottom - top) / frame.height}%`,
  }} />;
}

export function Detection({ mode }) {
  const camera = mode === "camera";
  const ModeIcon = camera ? Camera : ImageIcon;
  const video = useRef(null);
  const input = useRef(null);
  const preview = useRef(null);
  const request = useRef(0);
  const originalPhoto = useRef(undefined);
  const latestCapture = useRef(null);
  const photoSource = useRef(null);
  const controller = useRef(null);
  const [faces, setFaces] = useState([]);
  const [selected, setSelected] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const [frame, setFrame] = useState(null);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState(camera ? "Opening camera…" : "Choose a photo to get started.");
  const [error, setError] = useState("");
  const [scanning, setScanning] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [videoSize, setVideoSize] = useState({ width: 4, height: 3 });
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");

  const inspectPhoto = useCallback(async (file) => {
    controller.current?.abort();
    controller.current = new AbortController();
    const signal = controller.current.signal;
    const id = ++request.current;
    releasePhoto(photoSource.current?.photo);
    setFaces([]); setSelected(null); photoSource.current = null;
    setFrame(null);
    setResult(null);
    setError("");
    setSaveError("");
    latestCapture.current = null;
    setScanning(true);
    setStatus("Reading photo…");

    let photo;
    try {
      photo = await readPhoto(file);
    } catch {
      if (id === request.current) {
        setError("This image could not be opened. Try a JPEG, PNG, or WebP photo.");
        setScanning(false);
      }
      return;
    }

    if (id !== request.current) { releasePhoto(photo); return; }
    photoSource.current = { photo, file };
    setFrame({ ...previewOf(photo), id });
    setStatus("Checking the photo for a face…");
    try {
      const prediction = await estimateAge(photo, file, { signal });
      if (id !== request.current) return;
      setResult(prediction);
      setFaces(prediction?.raw?.detected_faces ?? []);
      setSelected(prediction ? { id: prediction.raw.selected_face_id, box: prediction.box } : null);
      if (prediction) latestCapture.current = { canvas: photo, result: prediction };
      if (!prediction) setError("No face was detected. Try a clear, front-facing photo.");
    } catch (problem) {
      console.error("Photo estimation failed", problem);
      if (id === request.current) setError(problem.message || "Prediction service unavailable.");
    } finally {
      if (id === request.current) setScanning(false);
    }
  }, []);

  async function selectFace(face) {
    const source = photoSource.current;
    if (saving || !source || !face || (face.id === selected?.id && !error)) return;
    controller.current?.abort();
    controller.current = new AbortController();
    const id = ++request.current;
    setSelected(face); setResult(null); latestCapture.current = null;
    setError(""); setSaveError(""); setScanning(true);
    setStatus("Estimating the selected face…");
    try {
      const prediction = await estimateAge(source.photo, source.file, { faceId: face.id, signal: controller.current.signal });
      if (id !== request.current) return;
      if (!prediction) throw new Error("The selected face is no longer available. Analyze the photo again.");
      setResult(prediction);
      latestCapture.current = { canvas: source.photo, result: prediction };
    } catch (problem) {
      if (id === request.current) setError(problem.message || "Selected-face prediction failed. Click the face to retry.");
    } finally {
      if (id === request.current) setScanning(false);
    }
  }

  useEffect(() => {
    if (camera) return;
    if (originalPhoto.current === undefined) originalPhoto.current = takePhoto() ?? null;
    if (originalPhoto.current) void inspectPhoto(originalPhoto.current);
    return () => {
      request.current += 1; controller.current?.abort();
      releasePhoto(photoSource.current?.photo); photoSource.current = null;
    };
  }, [camera, inspectPhoto]);

  useEffect(() => {
    if (!camera) return;
    const player = video.current;
    let closed = false;
    let stream;
    let timer;


    function stopCamera() {
      stream?.getTracks().forEach((track) => track.stop());
      if (player.srcObject === stream) player.srcObject = null;
    }

    async function scan() {
      if (closed) return;
      if (document.hidden || !player.videoWidth || player.readyState < 2) {
        timer = setTimeout(scan, 250);
        return;
      }

      try {
        const snapshot = createFrame(player, player.videoWidth, player.videoHeight, true, 640);
        const prediction = await estimateAge(snapshot);
        if (closed) return;
        if (!prediction) {

          latestCapture.current = null;
          setResult(null);
          setStatus("Center your face in the frame.");
        } else {
          const current = {
            ...prediction,
            frame: { width: snapshot.width, height: snapshot.height },
          };
          latestCapture.current = { canvas: snapshot, result: current, singleFrame: prediction };
          setResult(current);
        }
        timer = setTimeout(scan, 500);
      } catch (problem) {
        if (closed) return;
        console.error("Camera estimation failed", problem);
        setError(problem.message || "Prediction service unavailable.");
        setResult(null);
        latestCapture.current = null;
        setScanning(false);
      }
    }

    async function openCamera() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setError("Camera access requires HTTPS or localhost.");
        return;
      }

      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        if (closed) return stopCamera();
        stream.getVideoTracks()[0].addEventListener("ended", () => {
          if (closed) return;
          closed = true;
          clearTimeout(timer);
          stopCamera();
          latestCapture.current = null;
          setResult(null);
          setCameraReady(false);
          setScanning(false);
          setError("The camera disconnected. Connect it and try again.");
        });
        player.srcObject = stream;
        await player.play();
        if (closed) return;
        setCameraReady(true);
        setVideoSize({ width: player.videoWidth, height: player.videoHeight });
        setStatus("Preparing face detection…");
        setScanning(true);
        await scan();
      } catch (problem) {
        if (closed) return;
        stopCamera();
        setError(cameraErrors[problem.name] ?? "Camera access is unavailable. Try again.");
      }
    }

    timer = setTimeout(openCamera, 0);
    return () => {
      closed = true;
      clearTimeout(timer);
      stopCamera();
    };
  }, [camera, attempt]);

  function tryAgain() {
    if (!camera) {
      input.current.click();
      return;
    }
    setFrame(null);
    setResult(null);
    setError("");
    setSaveError("");
    setCameraReady(false);
    setScanning(false);
    latestCapture.current = null;
    setStatus("Opening camera…");
    setAttempt((previous) => previous + 1);
  }

  function changePhoto(event) {
    const [file] = event.target.files;
    event.target.value = "";
    if (file) void inspectPhoto(file);
  }

  async function download() {
    const capture = latestCapture.current;
    if (!capture?.result) return;
    setSaveError("");
    setSaving(true);
    try {
      await saveResult(previewOf(capture.canvas), capture.result);
    } catch {
      setSaveError("The result could not be saved. Please try again.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="detection screen" aria-labelledby="detection-title">
      <Link href="/" className="back-link"><ArrowLeft aria-hidden="true" /> Back to Home</Link>
      <header className="detection-header">
        <ModeIcon aria-hidden="true" />
        <div>
          <h1 id="detection-title">{camera ? "Live Camera Detection" : "Photo Detection"}</h1>
          <p>{camera ? "Look at the camera to estimate your age." : "Upload a photo. When several faces are found, click a face to estimate its age."}</p>
        </div>
      </header>
      <div className={`detection-grid ${result ? "has-result" : ""}`}>
        <div className="capture-panel">
          <div className="viewfinder" aria-busy={scanning}>
            {camera && (
              <div className="camera-preview" style={{ "--image-ratio": videoSize.width / videoSize.height }}>
                <video ref={video} muted autoPlay playsInline className={cameraReady ? "visible" : ""} />
                {result && <FaceBox box={result.box} frame={result.frame} />}
              </div>
            )}
            {frame ? (
              <div ref={preview} className="face-preview" style={{ "--image-ratio": frame.width / frame.height }}
                tabIndex={faces.length > 1 ? 0 : undefined} role="group"
                aria-label="Photo face selection. Click a face, or use left and right arrow keys."
                data-selected-face={selected?.id ?? ""}
                onPointerMove={event => { event.currentTarget.style.cursor = !camera && faceAtPoint(faces, frame, event.currentTarget.getBoundingClientRect(), event.clientX, event.clientY) ? "pointer" : "default"; }}
                onClick={event => { if (!camera) void selectFace(faceAtPoint(faces, frame, event.currentTarget.getBoundingClientRect(), event.clientX, event.clientY)); }}
                onKeyDown={event => { if (["ArrowLeft", "ArrowRight"].includes(event.key) && faces.length > 1) { event.preventDefault(); void selectFace(nextFace(faces, selected?.id, event.key === "ArrowRight" ? 1 : -1)); } }}>
                <img src={frame.src} alt="Uploaded photo" />
                {(selected || result) && <FaceBox box={selected?.box ?? result.box} frame={frame} />}
              </div>
            ) : !cameraReady && <ModeIcon className="viewfinder-icon" aria-hidden="true" />}
            {!result && !selected && (camera || !frame || scanning) && <ScanFrame className="viewfinder-guide" scanning={scanning} />}
            {!camera && frame && <LowResolutionNotice key={frame.id} previewRef={preview} source={frame.src} />}
            {cameraReady && <span className="live-indicator"><i /> Live</span>}
          </div>
          {error ? (
            <div className="detection-error" role="alert">
              <p>{error}</p>
              {camera && <Link href="/prediction/photo">Choose a photo instead</Link>}
            </div>
          ) : <ResultNotice result={result} status={status} camera={camera} />}
          <div className="detection-actions">
            {!camera && <input ref={input} type="file" accept="image/*" hidden onChange={changePhoto} />}
            <button className="button button-secondary" type="button" onClick={tryAgain} disabled={(!camera && scanning) || saving}>
              {result || camera ? <RotateCw aria-hidden="true" /> : <ImageIcon aria-hidden="true" />}
              {camera ? cameraReady ? "Restart Camera" : "Try Again" : result ? "Try Another" : "Select Photo"}
            </button>
            <button className="button button-secondary" type="button" onClick={download} disabled={!result || saving}>
              <Download aria-hidden="true" /> {saving ? "Saving…" : "Save Result"}
            </button>
            <ConditionReport key={camera ? attempt : `${frame?.id ?? "empty"}-${selected?.id ?? "default"}`} camera={camera}
              canCompare={Boolean(result) && (!result.raw?.selection_mode || result.raw.selection_mode !== "user_selected")} getCapture={() => latestCapture.current} />
          </div>
          {saveError && <p className="save-error" role="alert">{saveError}</p>}
        </div>
        <ResultDetails result={result} error={error} scanning={scanning} camera={camera} />
      </div>
    </section>
  );
}
