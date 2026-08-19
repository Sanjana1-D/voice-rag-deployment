"use client";

import { useCallback, useRef, useState } from "react";

interface MicButtonProps {
  disabled: boolean;
  isListening: boolean;
  onRecordingComplete: (blob: Blob) => void;
  onListeningChange: (listening: boolean) => void;
  onError: (message: string) => void;
}

// Hold/press-to-speak, per Section 8.2's "Press/hold or click-to-speak
// interaction" and "Live recording indicator" — implemented as hold
// (mousedown/touchstart starts recording, mouseup/touchend/mouseleave
// stops it), the more voice-assistant-idiomatic of the two options the
// spec offers, with a visible pulsing ring for the "Listening" state
// (Section 15.2) while held.
export default function MicButton({ disabled, isListening, onRecordingComplete, onListeningChange, onError }: MicButtonProps) {
  const [permissionDenied, setPermissionDenied] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const startTimeRef = useRef<number>(0);
  const streamRef = useRef<MediaStream | null>(null);

  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  }, []);

  const startRecording = useCallback(async () => {
    if (disabled || isListening) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      setPermissionDenied(false);

      const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        const durationSeconds = (performance.now() - startTimeRef.current) / 1000;
        const blob = new Blob(chunksRef.current, { type: mimeType || "audio/webm" });
        stopStream();
        onListeningChange(false);
        if (durationSeconds < 0.3) {
          onError("Recording was too short — hold the button while speaking.");
          return;
        }
        onRecordingComplete(blob);
      };

      mediaRecorderRef.current = recorder;
      startTimeRef.current = performance.now();
      recorder.start();
      onListeningChange(true);
    } catch (err) {
      setPermissionDenied(true);
      // Section 8.2: "Clear error state if microphone permission ... fails."
      onError(
        err instanceof DOMException && err.name === "NotAllowedError"
          ? "Microphone permission was denied. Allow microphone access, or use the text input below."
          : "Could not access the microphone. Use the text input below instead."
      );
    }
  }, [disabled, isListening, onListeningChange, onRecordingComplete, onError, stopStream]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  }, []);

  return (
    <div className="flex flex-col items-center gap-3">
      <button
        type="button"
        disabled={disabled}
        onMouseDown={startRecording}
        onMouseUp={stopRecording}
        onMouseLeave={stopRecording}
        onTouchStart={(e) => {
          e.preventDefault();
          startRecording();
        }}
        onTouchEnd={(e) => {
          e.preventDefault();
          stopRecording();
        }}
        aria-pressed={isListening}
        aria-label={isListening ? "Recording — release to stop" : "Hold to speak"}
        className={`relative flex h-24 w-24 items-center justify-center rounded-full border-2 transition-all duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-40 ${
          isListening
            ? "border-accent bg-accentSoft scale-105"
            : "border-panelBorder bg-panel hover:border-accent/60"
        }`}
      >
        {isListening && (
          <span className="absolute inset-0 animate-ping rounded-full border-2 border-accent opacity-60" />
        )}
        <MicIcon active={isListening} />
      </button>
      <span className="select-none text-xs font-medium tracking-widest text-muted">
        {isListening ? "LISTENING…" : "HOLD TO SPEAK"}
      </span>
      {permissionDenied && (
        <span className="max-w-xs text-center text-xs text-danger">
          Microphone unavailable — use the text input below.
        </span>
      )}
    </div>
  );
}

function MicIcon({ active }: { active: boolean }) {
  return (
    <svg
      width="32"
      height="32"
      viewBox="0 0 24 24"
      fill="none"
      stroke={active ? "#5eead4" : "#7c8791"}
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <rect x="9" y="2" width="6" height="12" rx="3" />
      <path d="M5 10a7 7 0 0 0 14 0" />
      <line x1="12" y1="19" x2="12" y2="22" />
    </svg>
  );
}
