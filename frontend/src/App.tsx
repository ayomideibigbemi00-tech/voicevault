import { DragEvent, FormEvent, useEffect, useRef, useState } from "react";
import {
  askVault,
  audioUrl,
  deleteRecording,
  exportMarkdownUrl,
  fetchHealth,
  fetchMarkdownText,
  fetchMe,
  formatTime,
  getAuthToken,
  getRecording,
  listRecordings,
  login,
  logout,
  reanalyzeRecording,
  renameRecording,
  setAuthToken,
  signup,
  uploadRecording,
} from "./api";
import type {
  AskResponse,
  AuthUser,
  HealthStatus,
  RecordingDetail,
  RecordingSummary,
} from "./types";

type DetailTab = "notes" | "actions" | "flashcards" | "transcript";
type MainView = "studio" | "ask";
type RecordSource = "mic" | "tab" | null;

const PROCESSING_STATUSES = new Set(["transcribing", "analyzing", "indexing"]);

function pickAudioMimeType(): string {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  for (const mime of candidates) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

/* Minimal crisp inline SVG icons */
const IconWave = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
    <path d="M4 12v0M8 8v8M12 4v16M16 8v8M20 12v0" />
  </svg>
);

const IconScreen = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <rect x="2" y="3" width="20" height="14" rx="2" />
    <path d="M8 21h8M12 17v4" />
  </svg>
);

const IconMic = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <rect x="9" y="2" width="6" height="12" rx="3" />
    <path d="M5 10a7 7 0 0 0 14 0M12 19v3" />
  </svg>
);

const IconUpload = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="17 8 12 3 7 8" />
    <line x1="12" y1="3" x2="12" y2="15" />
  </svg>
);

const IconDownload = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="7 10 12 15 17 10" />
    <line x1="12" y1="15" x2="12" y2="3" />
  </svg>
);

const IconCopy = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <rect x="9" y="9" width="13" height="13" rx="2" />
    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
  </svg>
);

const IconRefresh = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="23 4 23 10 17 10" />
    <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
  </svg>
);

const IconSearch = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="11" cy="11" r="8" />
    <line x1="21" y1="21" x2="16.65" y2="16.65" />
  </svg>
);

const IconTrash = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="3 6 5 6 21 6" />
    <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
    <path d="M10 11v6M14 11v6" />
  </svg>
);

const IconTheme = ({ dark }: { dark: boolean }) =>
  dark ? (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
    </svg>
  ) : (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
    </svg>
  );

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    localStorage.getItem("vv_theme") === "dark" ? "dark" : "light"
  );
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [authName, setAuthName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [recordings, setRecordings] = useState<RecordingSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<RecordingDetail | null>(null);
  const [mainView, setMainView] = useState<MainView>("studio");
  const [activeTab, setActiveTab] = useState<DetailTab>("notes");

  // Upload, drag-drop & recording state
  const [titleInput, setTitleInput] = useState("");
  const [modeInput, setModeInput] = useState<"lecture" | "meeting">("lecture");
  const [mixMicWithTab, setMixMicWithTab] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recordSource, setRecordSource] = useState<RecordSource>(null);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [audioLevel, setAudioLevel] = useState(0);

  // Studio actions: rename, copy, re-analyze, live playback sync
  const [editingTitle, setEditingTitle] = useState(false);
  const [draftTitle, setDraftTitle] = useState("");
  const [reanalyzing, setReanalyzing] = useState(false);
  const [copiedMd, setCopiedMd] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const activeStreamsRef = useRef<MediaStream[]>([]);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const meterRafRef = useRef<number | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [transcriptQuery, setTranscriptQuery] = useState("");
  const [flippedCards, setFlippedCards] = useState<Record<number, boolean>>({});
  const [checkedActions, setCheckedActions] = useState<Record<number, boolean>>({});

  // Cross-vault RAG Q&A
  const [question, setQuestion] = useState("");
  const [qaScope, setQaScope] = useState<"all" | "current">("all");
  const [asking, setAsking] = useState(false);
  const [qaResult, setQaResult] = useState<AskResponse | null>(null);

  const isRecording = recordSource !== null;
  const anyProcessing =
    (detail && PROCESSING_STATUSES.has(detail.status)) ||
    recordings.some((r) => PROCESSING_STATUSES.has(r.status));

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("vv_theme", theme);
  }, [theme]);

  useEffect(() => {
    void refreshInitial();
    return () => cleanupRecordingResources();
  }, []);

  // Poll cleanly while any recording is transcribing/analyzing/indexing in the background
  useEffect(() => {
    if (!anyProcessing) return;
    const id = window.setInterval(async () => {
      try {
        const list = await listRecordings();
        setRecordings(list);
        if (selectedId) {
          const rec = await getRecording(selectedId);
          setDetail(rec);
        }
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => clearInterval(id);
  }, [anyProcessing, selectedId]);

  async function refreshInitial() {
    try {
      const h = await fetchHealth();
      setHealth(h);
      if (h.auth_required) {
        if (!getAuthToken()) {
          setAuthChecked(true);
          return;
        }
        try {
          const me = await fetchMe();
          setAuthUser(me.user);
        } catch {
          setAuthToken(null);
          setAuthChecked(true);
          return;
        }
      }
      setAuthChecked(true);
      const list = await listRecordings();
      setRecordings(list);
      if (list.length > 0 && !selectedId) {
        await openRecording(list[0].id);
      }
    } catch (err) {
      setAuthChecked(true);
      setError(err instanceof Error ? err.message : "Failed to connect to VoiceVault backend.");
    }
  }

  async function handleAuthSubmit(e: FormEvent) {
    e.preventDefault();
    setAuthBusy(true);
    setAuthError(null);
    try {
      const res =
        authMode === "signup"
          ? await signup(authName.trim(), authEmail.trim(), authPassword)
          : await login(authEmail.trim(), authPassword);
      setAuthToken(res.token);
      setAuthUser(res.user);
      setAuthPassword("");
      const list = await listRecordings();
      setRecordings(list);
      if (list.length > 0) {
        await openRecording(list[0].id);
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleSignOut() {
    await logout();
    setAuthUser(null);
    setRecordings([]);
    setSelectedId(null);
    setDetail(null);
    setQaResult(null);
  }

  async function openRecording(id: string, seekTo?: number) {
    setError(null);
    setSelectedId(id);
    setMainView("studio");
    setEditingTitle(false);
    setFlippedCards({});
    setCheckedActions({});
    setCurrentTime(0);
    try {
      const rec = await getRecording(id);
      setDetail(rec);
      if (typeof seekTo === "number") {
        setTimeout(() => jumpTo(seekTo), 120);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load recording.");
    }
  }

  function jumpTo(seconds: number) {
    const el = audioRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, seconds);
    void el.play().catch(() => {});
  }

  function cleanupRecordingResources() {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (meterRafRef.current) {
      cancelAnimationFrame(meterRafRef.current);
      meterRafRef.current = null;
    }
    for (const stream of activeStreamsRef.current) {
      stream.getTracks().forEach((t) => t.stop());
    }
    activeStreamsRef.current = [];
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    setAudioLevel(0);
  }

  function startLevelMeter(ctx: AudioContext, sourceNode: AudioNode) {
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    sourceNode.connect(analyser);
    const data = new Uint8Array(analyser.frequencyBinCount);

    const tick = () => {
      analyser.getByteTimeDomainData(data);
      let sumSq = 0;
      for (let i = 0; i < data.length; i++) {
        const norm = (data[i] - 128) / 128;
        sumSq += norm * norm;
      }
      const rms = Math.sqrt(sumSq / data.length);
      setAudioLevel(Math.min(100, Math.round(rms * 280)));
      meterRafRef.current = requestAnimationFrame(tick);
    };
    meterRafRef.current = requestAnimationFrame(tick);
  }

  async function submitAudioBlob(
    blob: Blob,
    filename: string,
    title: string,
    mode: "lecture" | "meeting"
  ) {
    setUploading(true);
    setError(null);
    try {
      const created = await uploadRecording(blob, filename, title, mode, true);
      setTitleInput("");
      const list = await listRecordings();
      setRecordings(list);
      setSelectedId(created.id);
      setDetail(created);
      setMainView("studio");
      setActiveTab("notes");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  function launchRecorder(
    recordStream: MediaStream,
    sourceKind: "mic" | "tab",
    capturedTitle: string,
    capturedMode: "lecture" | "meeting"
  ) {
    const mimeType = pickAudioMimeType();
    const recorder = mimeType
      ? new MediaRecorder(recordStream, { mimeType, audioBitsPerSecond: 64000 })
      : new MediaRecorder(recordStream);

    chunksRef.current = [];
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunksRef.current.push(e.data);
    };

    recorder.onstop = async () => {
      cleanupRecordingResources();
      setRecordSource(null);

      const blob = new Blob(chunksRef.current, {
        type: recorder.mimeType || "audio/webm",
      });
      if (blob.size < 1000) {
        setError("Recording was too short or no audio was captured.");
        return;
      }

      const stamp = new Date().toISOString().slice(0, 16).replace("T", "_").replace(":", "-");
      const prefix = sourceKind === "tab" ? "meet" : "mic";
      const finalTitle =
        capturedTitle.trim() ||
        `${capturedMode === "lecture" ? "Class" : "Meeting"} ${stamp}`;

      await submitAudioBlob(blob, `${prefix}_${stamp}.webm`, finalTitle, capturedMode);
    };

    recorder.start(2000);
    mediaRecorderRef.current = recorder;
    setRecordSource(sourceKind);
    setRecordSeconds(0);
    timerRef.current = window.setInterval(() => setRecordSeconds((s) => s + 1), 1000);
  }

  async function startMicRecording() {
    setError(null);
    try {
      const micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      activeStreamsRef.current = [micStream];
      const ctx = new AudioContext();
      audioCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(micStream);
      startLevelMeter(ctx, src);
      launchRecorder(micStream, "mic", titleInput, modeInput);
    } catch {
      setError("Microphone access denied or unavailable.");
    }
  }

  async function startTabRecording() {
    setError(null);
    if (!navigator.mediaDevices?.getDisplayMedia) {
      setError("Browser tab audio capture requires Chrome or Edge.");
      return;
    }

    try {
      const displayStream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        } as MediaTrackConstraints,
      });

      const tabAudioTracks = displayStream.getAudioTracks();
      if (tabAudioTracks.length === 0) {
        displayStream.getTracks().forEach((t) => t.stop());
        setError(
          'No tab audio detected. When selecting your Google Meet tab, make sure "Share tab audio" is switched on.'
        );
        return;
      }

      displayStream.getVideoTracks().forEach((t) => t.stop());
      const tabOnlyStream = new MediaStream(tabAudioTracks);
      const streams: MediaStream[] = [tabOnlyStream];

      const ctx = new AudioContext();
      audioCtxRef.current = ctx;
      const dest = ctx.createMediaStreamDestination();
      const tabSource = ctx.createMediaStreamSource(tabOnlyStream);
      tabSource.connect(dest);

      if (mixMicWithTab) {
        try {
          const micStream = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true },
          });
          streams.push(micStream);
          const micSource = ctx.createMediaStreamSource(micStream);
          micSource.connect(dest);
        } catch {
          // Continue with tab audio only
        }
      }

      activeStreamsRef.current = streams;
      startLevelMeter(ctx, tabSource);

      tabAudioTracks[0].onended = () => {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
          mediaRecorderRef.current.stop();
        }
      };

      launchRecorder(dest.stream, "tab", titleInput, modeInput);
    } catch (err) {
      cleanupRecordingResources();
      if (err instanceof DOMException && err.name === "NotAllowedError") {
        return;
      }
      setError("Could not start Google Meet / tab audio capture.");
    }
  }

  function stopRecording() {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragActive(false);
    if (uploading || isRecording) return;
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void submitAudioBlob(file, file.name, titleInput, modeInput);
    }
  }

  async function handleSaveRename(e: FormEvent) {
    e.preventDefault();
    if (!detail || !draftTitle.trim()) return;
    try {
      const updated = await renameRecording(detail.id, draftTitle.trim());
      setDetail(updated);
      setRecordings(await listRecordings());
      setEditingTitle(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Rename failed.");
    }
  }

  async function handleReanalyze() {
    if (!detail) return;
    setReanalyzing(true);
    setError(null);
    try {
      const updated = await reanalyzeRecording(detail.id);
      setDetail(updated);
      setRecordings(await listRecordings());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Re-analysis failed.");
    } finally {
      setReanalyzing(false);
    }
  }

  async function handleCopyMarkdown() {
    if (!detail) return;
    try {
      const md = await fetchMarkdownText(detail.id);
      await navigator.clipboard.writeText(md);
      setCopiedMd(true);
      setTimeout(() => setCopiedMd(false), 1800);
    } catch {
      setError("Could not copy Markdown to clipboard.");
    }
  }

  async function handleDelete(id: string) {
    setError(null);
    try {
      await deleteRecording(id);
      const list = await listRecordings();
      setRecordings(list);
      if (selectedId === id) {
        setSelectedId(list[0]?.id ?? null);
        if (list[0]) {
          setDetail(await getRecording(list[0].id));
        } else {
          setDetail(null);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
    }
  }

  async function handleAsk(e: FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    setAsking(true);
    setError(null);
    try {
      const res = await askVault(
        question.trim(),
        qaScope === "current" && selectedId ? selectedId : undefined
      );
      setQaResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Q&A request failed.");
    } finally {
      setAsking(false);
    }
  }

  const filteredSegments =
    detail?.segments.filter((s) =>
      transcriptQuery.trim()
        ? s.text.toLowerCase().includes(transcriptQuery.trim().toLowerCase()) ||
          s.speaker.toLowerCase().includes(transcriptQuery.trim().toLowerCase())
        : true
    ) ?? [];

  const isDetailProcessing = Boolean(detail && PROCESSING_STATUSES.has(detail.status));

  if (health?.auth_required && authChecked && !authUser) {
    return (
      <div className="auth-shell">
        <div className="auth-card">
          <div className="brand-bar">
            <div className="brand-mark">
              <IconWave />
            </div>
            <div>
              <div className="brand-name">VoiceVault</div>
              <div className="brand-tag">Private Lecture &amp; Meeting Notebook</div>
            </div>
          </div>
          <h1>{authMode === "login" ? "Sign in to your vault" : "Create your account"}</h1>
          <p className="muted-copy">
            Your recordings, notes, and flashcards stay strictly private to your account.
          </p>
          {authError && <div className="alert-error auth-alert">{authError}</div>}
          <form className="auth-form" onSubmit={handleAuthSubmit}>
            {authMode === "signup" && (
              <input
                type="text"
                className="field-input"
                placeholder="Your name"
                value={authName}
                onChange={(e) => setAuthName(e.target.value)}
                required
              />
            )}
            <input
              type="email"
              className="field-input"
              placeholder="Email address"
              value={authEmail}
              onChange={(e) => setAuthEmail(e.target.value)}
              required
            />
            <input
              type="password"
              className="field-input"
              placeholder={authMode === "signup" ? "Password (min 8 characters)" : "Password"}
              value={authPassword}
              onChange={(e) => setAuthPassword(e.target.value)}
              minLength={authMode === "signup" ? 8 : 1}
              required
            />
            <button type="submit" className="btn btn-forest btn-block" disabled={authBusy}>
              {authBusy ? "Please wait…" : authMode === "login" ? "Sign In" : "Create Account"}
            </button>
          </form>
          <button
            type="button"
            className="auth-switch"
            onClick={() => {
              setAuthMode((m) => (m === "login" ? "signup" : "login"));
              setAuthError(null);
            }}
          >
            {authMode === "login"
              ? "New here? Create an account"
              : "Already have an account? Sign in"}
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      className={`shell ${dragActive ? "is-dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        if (!dragActive) setDragActive(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragActive(false);
      }}
      onDrop={handleDrop}
    >
      {dragActive && (
        <div className="drop-overlay">
          <div className="drop-card">
            <IconUpload />
            <strong>Drop audio or MP4 file to transcribe locally</strong>
            <span>MP3, WAV, M4A, WebM, OGG, FLAC, or MP4</span>
          </div>
        </div>
      )}

      <aside className="sidebar">
        <div className="brand-bar">
          <div className="brand-mark">
            <IconWave />
          </div>
          <div>
            <div className="brand-name">VoiceVault</div>
            <div className="brand-tag">Offline Audio Notebook</div>
          </div>
        </div>

        <section className="capture-box">
          <div className="field-label">New Session</div>
          <input
            type="text"
            className="field-input"
            placeholder="Session title (optional)"
            value={titleInput}
            onChange={(e) => setTitleInput(e.target.value)}
            disabled={uploading || isRecording}
          />

          <div className="segmented" role="group" aria-label="Session type">
            <button
              type="button"
              className={modeInput === "lecture" ? "active" : ""}
              onClick={() => setModeInput("lecture")}
              disabled={isRecording}
            >
              Lecture
            </button>
            <button
              type="button"
              className={modeInput === "meeting" ? "active" : ""}
              onClick={() => setModeInput("meeting")}
              disabled={isRecording}
            >
              Meeting
            </button>
          </div>

          {!isRecording ? (
            <>
              <button
                type="button"
                className="btn btn-forest btn-block"
                onClick={startTabRecording}
                disabled={uploading}
                title="Capture Google Meet, Zoom Web, or YouTube tab audio"
              >
                <IconScreen />
                <span>Record Meet / Tab Audio</span>
              </button>

              <label className="check-inline">
                <input
                  type="checkbox"
                  checked={mixMicWithTab}
                  onChange={(e) => setMixMicWithTab(e.target.checked)}
                  disabled={uploading}
                />
                <span>Mix in my microphone</span>
              </label>

              <div className="secondary-actions">
                <button
                  type="button"
                  className="btn btn-outline"
                  onClick={startMicRecording}
                  disabled={uploading}
                >
                  <IconMic />
                  <span>Mic</span>
                </button>
                <label className={`btn btn-outline ${uploading ? "is-disabled" : ""}`}>
                  <IconUpload />
                  <span>Upload</span>
                  <input
                    type="file"
                    accept="audio/*,video/mp4,.mp3,.wav,.m4a,.webm,.ogg,.flac,.mp4"
                    hidden
                    disabled={uploading}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) void submitAudioBlob(file, file.name, titleInput, modeInput);
                      e.target.value = "";
                    }}
                  />
                </label>
              </div>
            </>
          ) : (
            <div className="live-card">
              <div className="live-head">
                <span className="live-indicator" />
                <span>
                  {recordSource === "tab" ? "Capturing Tab" : "Recording Mic"}
                </span>
                <span className="live-clock">{formatTime(recordSeconds)}</span>
              </div>
              <div className="meter" aria-label="Incoming audio level">
                <div className="meter-bar" style={{ width: `${audioLevel}%` }} />
              </div>
              <button type="button" className="btn btn-stop btn-block" onClick={stopRecording}>
                Stop &amp; Transcribe
              </button>
            </div>
          )}

          {uploading && <div className="progress-note">Uploading audio to local vault…</div>}
        </section>

        <div className="library-head">
          <span>Library</span>
          <span className="count-pill">{recordings.length}</span>
        </div>

        <div className="library-list">
          {recordings.length === 0 ? (
            <div className="library-empty">
              Drag &amp; drop an audio file anywhere, or record a Google Meet class above.
            </div>
          ) : (
            recordings.map((r) => (
              <div
                key={r.id}
                className={`library-item ${selectedId === r.id && mainView === "studio" ? "is-active" : ""}`}
                onClick={() => void openRecording(r.id)}
              >
                <div className="library-item-row">
                  <span className="library-title">{r.title}</span>
                  <button
                    type="button"
                    className="icon-del"
                    aria-label={`Delete ${r.title}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      void handleDelete(r.id);
                    }}
                  >
                    <IconTrash />
                  </button>
                </div>
                <div className="library-meta">
                  <span className="kind-tag">{r.mode}</span>
                  {PROCESSING_STATUSES.has(r.status) ? (
                    <span className="status-working">{r.status}…</span>
                  ) : r.status === "error" ? (
                    <span className="status-err">failed</span>
                  ) : (
                    <>
                      <span>{formatTime(r.duration_sec)}</span>
                      <span>{r.segment_count} segments</span>
                    </>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        <div className="engine-footer">
          <div className="engine-pill">
            <span className={`dot ${health?.whisper_installed ? "dot-on" : "dot-warn"}`} />
            <span>{health?.whisper_backend ?? `Whisper ${health?.whisper_model ?? "base"}`}</span>
          </div>
          <div className="engine-pill">
            <span
              className={`dot ${
                health?.llm_backend && health.llm_backend !== "Offline fallback"
                  ? "dot-on"
                  : "dot-warn"
              }`}
            />
            <span>{health?.llm_backend ?? "Offline fallback"}</span>
          </div>
          {health?.auth_required && authUser && (
            <div className="account-bar">
              <span>{authUser.name}</span>
              <button type="button" className="signout-link" onClick={() => void handleSignOut()}>
                Sign out
              </button>
            </div>
          )}
        </div>
      </aside>

      <main className="main">
        <header className="header">
          <nav className="nav-tabs" aria-label="Workspace view">
            <button
              type="button"
              className={mainView === "studio" ? "active" : ""}
              onClick={() => setMainView("studio")}
            >
              Notebook
            </button>
            <button
              type="button"
              className={mainView === "ask" ? "active" : ""}
              onClick={() => setMainView("ask")}
            >
              Ask Library
            </button>
          </nav>

          <div className="header-right">
            {detail && mainView === "studio" && detail.status === "ready" && (
              <>
                <button
                  type="button"
                  className="btn btn-outline btn-sm"
                  onClick={() => void handleReanalyze()}
                  disabled={reanalyzing}
                  title="Re-generate notes & flashcards using current Ollama model"
                >
                  <IconRefresh />
                  <span>{reanalyzing ? "Analyzing…" : "Re-Analyze"}</span>
                </button>
                <button
                  type="button"
                  className="btn btn-outline btn-sm"
                  onClick={() => void handleCopyMarkdown()}
                >
                  <IconCopy />
                  <span>{copiedMd ? "Copied" : "Copy .md"}</span>
                </button>
                <a className="btn btn-outline btn-sm" href={exportMarkdownUrl(detail.id)}>
                  <IconDownload />
                  <span>Export</span>
                </a>
              </>
            )}
            <button
              type="button"
              className="theme-btn"
              aria-label="Toggle theme"
              title="Switch light / dark moss theme"
              onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            >
              <IconTheme dark={theme === "dark"} />
            </button>
          </div>
        </header>

        {error && <div className="alert-error">{error}</div>}

        {mainView === "ask" ? (
          <section className="content-wrap">
            <div className="page-intro">
              <h1>Ask Across Your Library</h1>
              <p>
                Hybrid keyword + semantic search across every recorded lecture and meeting, with
                exact timestamp citations.
              </p>
            </div>

            <form onSubmit={handleAsk} className="ask-bar">
              <div className="search-field">
                <IconSearch />
                <input
                  type="text"
                  placeholder="Ask a question across your classes or meetings…"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                />
              </div>
              <select
                className="scope-select"
                value={qaScope}
                onChange={(e) => setQaScope(e.target.value as "all" | "current")}
              >
                <option value="all">All sessions</option>
                <option value="current" disabled={!selectedId}>
                  Current session
                </option>
              </select>
              <button type="submit" className="btn btn-forest" disabled={asking}>
                {asking ? "Searching…" : "Ask"}
              </button>
            </form>

            {qaResult && (
              <div className="answer-stack">
                <div className="answer-card">
                  <div className="answer-badges">
                    <span className="soft-badge">{qaResult.retrieval_mode}</span>
                    <span className="soft-badge">{qaResult.provider}</span>
                  </div>
                  <div className="answer-body">{qaResult.answer}</div>
                </div>

                {qaResult.citations.length > 0 && (
                  <div className="sources-section">
                    <h2>Sources</h2>
                    <div className="sources-grid">
                      {qaResult.citations.map((c) => (
                        <button
                          key={c.segment_id}
                          type="button"
                          className="source-card"
                          onClick={() => void openRecording(c.recording_id, c.start_sec)}
                        >
                          <div className="source-top">
                            <span className="source-title">{c.recording_title}</span>
                            <span className="ts-chip">{formatTime(c.start_sec)}</span>
                          </div>
                          <p>{c.text}</p>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        ) : !detail ? (
          <section className="content-wrap empty-hero">
            <div className="empty-card">
              <div className="empty-eyebrow">Local-First Edge AI</div>
              <h1>Turn any class or meeting into searchable notes.</h1>
              <p>
                Click <strong>Record Meet / Tab Audio</strong> on the left to capture a live Google
                Meet class directly in Chrome or Edge (toggle <em>Share tab audio</em> on), or
                drag &amp; drop an audio/MP4 file anywhere on this page.
              </p>
              <div className="empty-steps">
                <div className="step-item">
                  <span className="step-num">01</span>
                  <div>
                    <strong>Capture</strong>
                    <span>Record Google Meet tab audio, mic, or drop MP3/WAV/MP4</span>
                  </div>
                </div>
                <div className="step-item">
                  <span className="step-num">02</span>
                  <div>
                    <strong>Synthesize</strong>
                    <span>Whisper + local Ollama extract notes, actions &amp; flashcards</span>
                  </div>
                </div>
                <div className="step-item">
                  <span className="step-num">03</span>
                  <div>
                    <strong>Recall</strong>
                    <span>Click any timestamp to replay or ask across all past classes</span>
                  </div>
                </div>
              </div>
            </div>
          </section>
        ) : isDetailProcessing ? (
          <section className="content-wrap">
            <div className="processing-card">
              <div className="empty-eyebrow">Processing Locally in Background</div>
              <h1>{detail.title}</h1>
              <p>{detail.progress_message || "Working on your recording…"}</p>
              <div className="indeterminate-bar">
                <div className="indeterminate-fill" />
              </div>
              <div className="stage-pills">
                <span className={detail.status === "transcribing" ? "stage-on" : ""}>1. Transcribe</span>
                <span className={detail.status === "analyzing" ? "stage-on" : ""}>2. Notes &amp; Flashcards</span>
                <span className={detail.status === "indexing" ? "stage-on" : ""}>3. Hybrid RAG Index</span>
              </div>
            </div>
          </section>
        ) : detail.status === "error" ? (
          <section className="content-wrap">
            <div className="alert-error">
              <strong>Processing failed for "{detail.title}":</strong>{" "}
              {detail.error_message || "Unknown error"}
            </div>
          </section>
        ) : (
          <section className="content-wrap">
            <div className="doc-header">
              <div className="doc-meta-row">
                <span className="soft-badge">{detail.mode}</span>
                <span>{formatTime(detail.duration_sec)}</span>
                <span>&middot;</span>
                <span>{detail.language.toUpperCase()}</span>
                <span>&middot;</span>
                <span>{detail.segments.length} segments</span>
                {detail.analysis_provider && (
                  <>
                    <span>&middot;</span>
                    <span>{detail.analysis_provider}</span>
                  </>
                )}
              </div>

              {editingTitle ? (
                <form className="rename-form" onSubmit={handleSaveRename}>
                  <input
                    className="field-input"
                    value={draftTitle}
                    onChange={(e) => setDraftTitle(e.target.value)}
                    autoFocus
                  />
                  <button type="submit" className="btn btn-forest btn-sm">
                    Save
                  </button>
                  <button
                    type="button"
                    className="btn btn-outline btn-sm"
                    onClick={() => setEditingTitle(false)}
                  >
                    Cancel
                  </button>
                </form>
              ) : (
                <h1
                  className="doc-title editable-title"
                  title="Click to rename session"
                  onClick={() => {
                    setDraftTitle(detail.title);
                    setEditingTitle(true);
                  }}
                >
                  {detail.title}
                </h1>
              )}
            </div>

            <div className="player-card">
              <audio
                ref={audioRef}
                controls
                className="audio-el"
                src={audioUrl(detail.id)}
                preload="metadata"
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
              />
            </div>

            <div className="subtabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "notes"}
                className={activeTab === "notes" ? "active" : ""}
                onClick={() => setActiveTab("notes")}
              >
                Notes <span>{detail.key_points.length}</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "actions"}
                className={activeTab === "actions" ? "active" : ""}
                onClick={() => setActiveTab("actions")}
              >
                Action Items <span>{detail.action_items.length}</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "flashcards"}
                className={activeTab === "flashcards" ? "active" : ""}
                onClick={() => setActiveTab("flashcards")}
              >
                Flashcards <span>{detail.flashcards.length}</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "transcript"}
                className={activeTab === "transcript" ? "active" : ""}
                onClick={() => setActiveTab("transcript")}
              >
                Transcript <span>{detail.segments.length}</span>
              </button>
            </div>

            {activeTab === "notes" && (
              <div className="section-stack">
                <div className="summary-callout">
                  <div className="callout-label">Summary</div>
                  <p>{detail.summary || "No summary generated."}</p>
                </div>

                <div className="block-head">Key Takeaways</div>
                {detail.key_points.length === 0 ? (
                  <p className="muted-copy">No key points extracted.</p>
                ) : (
                  <ul className="notes-list">
                    {detail.key_points.map((kp, i) => (
                      <li key={i}>
                        <button type="button" className="ts-chip" onClick={() => jumpTo(kp.start_sec)}>
                          {formatTime(kp.start_sec)}
                        </button>
                        <span>{kp.text}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {activeTab === "actions" && (
              <div className="section-stack">
                {detail.action_items.length === 0 ? (
                  <p className="muted-copy">No action items detected in this session.</p>
                ) : (
                  <ul className="notes-list">
                    {detail.action_items.map((item, i) => {
                      const done = Boolean(checkedActions[i]);
                      return (
                        <li key={i} className={done ? "is-done" : ""}>
                          <input
                            type="checkbox"
                            className="action-check"
                            checked={done}
                            onChange={() =>
                              setCheckedActions((prev) => ({ ...prev, [i]: !prev[i] }))
                            }
                          />
                          <div className="action-body">
                            <span className="action-task">{item.task}</span>
                            <span className="action-owner">{item.owner}</span>
                          </div>
                          <button type="button" className="ts-chip" onClick={() => jumpTo(item.start_sec)}>
                            {formatTime(item.start_sec)}
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            )}

            {activeTab === "flashcards" && (
              <div className="cards-grid">
                {detail.flashcards.length === 0 ? (
                  <p className="muted-copy">No study flashcards generated for this session.</p>
                ) : (
                  detail.flashcards.map((card, i) => {
                    const flipped = Boolean(flippedCards[i]);
                    return (
                      <div
                        key={i}
                        className={`study-card ${flipped ? "is-flipped" : ""}`}
                        onClick={() =>
                          setFlippedCards((prev) => ({ ...prev, [i]: !prev[i] }))
                        }
                      >
                        <div className="study-card-top">
                          <span className="study-label">
                            {flipped ? "Answer" : `Card ${i + 1}`}
                          </span>
                          <button
                            type="button"
                            className="ts-chip"
                            onClick={(e) => {
                              e.stopPropagation();
                              jumpTo(card.start_sec);
                            }}
                          >
                            {formatTime(card.start_sec)}
                          </button>
                        </div>
                        <p className="study-text">{flipped ? card.answer : card.question}</p>
                        <span className="study-hint">
                          {flipped ? "Click to show question" : "Click to reveal answer"}
                        </span>
                      </div>
                    );
                  })
                )}
              </div>
            )}

            {activeTab === "transcript" && (
              <div className="section-stack">
                <div className="search-field">
                  <IconSearch />
                  <input
                    type="text"
                    placeholder="Filter transcript by keyword or speaker…"
                    value={transcriptQuery}
                    onChange={(e) => setTranscriptQuery(e.target.value)}
                  />
                </div>
                <div className="transcript-feed">
                  {filteredSegments.map((seg) => {
                    const isPlayingSeg =
                      currentTime > 0 &&
                      currentTime >= seg.start_sec &&
                      currentTime <= seg.end_sec + 0.35;
                    return (
                      <div
                        key={seg.id}
                        className={`transcript-row ${isPlayingSeg ? "is-playing" : ""}`}
                      >
                        <button
                          type="button"
                          className="ts-chip"
                          onClick={() => jumpTo(seg.start_sec)}
                        >
                          {formatTime(seg.start_sec)}
                        </button>
                        <div className="transcript-content">
                          <span className="speaker-label">{seg.speaker}</span>
                          <p>{seg.text}</p>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
