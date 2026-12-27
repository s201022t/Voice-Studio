import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, post, type Clip, type Language, type State } from "./api";
import { Recorder } from "./recorder";
import { Training } from "./Training";

const TARGET_SECONDS = 12 * 60;
const minutes = (seconds: number) => `${Math.floor(seconds / 60)}分${String(Math.floor(seconds % 60)).padStart(2, "0")}秒`;

export function Learn({ state, refresh, visible }: { state: State; refresh: () => Promise<void>; visible: boolean }) {
  const [language, setLanguage] = useState<Language>("ja");
  const [scripts, setScripts] = useState<Record<Language, string[]>>({ ja: [], en: [] });
  const [index, setIndex] = useState(0);
  const [phase, setPhase] = useState<"idle" | "recording" | "saving" | "review">("idle");
  const [clip, setClip] = useState<Clip | null>(null);
  const [error, setError] = useState("");
  const [level, setLevel] = useState(0);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState(() => localStorage.getItem("microphone") ?? "");
  const [ready, setReady] = useState(false);
  const recorder = useRef<Recorder | null>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const placed = useRef(false);

  useEffect(() => {
    Promise.all([api<string[]>("/script/ja"), api<string[]>("/script/en")]).then(([ja, en]) => setScripts({ ja, en })).catch((e: Error) => setError(e.message));
    return () => recorder.current?.close();
  }, []);

  const recorded = useMemo(() => new Map(state.clips.map((c) => [c.sentence, c])), [state.clips]);
  const lines = scripts[language];
  const sentence = lines[index] ?? "";
  const saved = recorded.get(sentence);
  const seconds = (lang: Language) => state.clips.filter((c) => c.language === lang).reduce((sum, c) => sum + c.seconds, 0);
  const jobActive = ["queued", "running", "stopping"].includes(state.job?.status ?? "");

  const nextIndex = useCallback((list: string[], from: number, skip?: string) => {
    for (let i = 0; i < list.length; i++) {
      const at = (from + i) % list.length;
      if (!recorded.has(list[at]) && list[at] !== skip) return at;
    }
    return Math.min(from, Math.max(0, list.length - 1));
  }, [recorded]);

  useEffect(() => {
    if (!placed.current && scripts.ja.length) {
      placed.current = true;
      setIndex(nextIndex(scripts.ja, 0));
    }
  }, [scripts, nextIndex]);

  const discard = useCallback(async () => {
    if (clip) await api(`/clips/${clip.id}`, { method: "DELETE" }).catch(() => undefined);
    setClip(null);
    setPhase("idle");
  }, [clip]);

  const go = async (at: number, lang: Language = language) => {
    if (phase === "recording" || phase === "saving") return;
    await discard();
    setError("");
    setLanguage(lang);
    setIndex(at);
  };

  const openMicrophone = useCallback(async (id: string) => {
    recorder.current?.close();
    recorder.current = null;
    setReady(false);
    try {
      recorder.current = await Recorder.open(id, setLevel);
      setDevices((await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput" && !["default", "communications"].includes(d.deviceId)));
      setDeviceId(recorder.current.deviceId);
      localStorage.setItem("microphone", recorder.current.deviceId);
      setReady(true);
      setError("");
      return true;
    } catch (e) {
      const name = (e as DOMException).name;
      if (name === "OverconstrainedError" && id) {
        localStorage.removeItem("microphone");
        setError("前回のマイクが見つかりません。もう一度押すと、既定のマイクを使います。");
        setDeviceId("");
      } else if (name === "NotAllowedError") setError("マイクの使用が許可されていません。アドレスバーの設定から許可してください。");
      else if (name === "NotFoundError") setError("マイクが見つかりません。接続を確認してください。");
      else setError("マイクを開けません。他のアプリが使っていないか確認してください。");
      return false;
    }
  }, []);

  const begin = useCallback(async () => {
    setError("");
    if (!recorder.current) {
      await openMicrophone(deviceId);
      return;
    }
    if (clip) await discard();
    recorder.current.start();
    setPhase("recording");
  }, [clip, deviceId, discard, openMicrophone]);

  const finish = useCallback(async () => {
    setPhase("saving");
    const blob = await recorder.current!.stop();
    try {
      setClip(await api<Clip>(`/clips?${new URLSearchParams({ sentence, language })}`, { method: "POST", body: blob }));
      setPhase("review");
    } catch (e) {
      setError((e as Error).message);
      setPhase("idle");
    }
  }, [sentence, language]);

  const blocked = clip?.issues.some((i) => i.level === "error") ?? false;
  const accept = useCallback(async () => {
    if (!clip || blocked) return;
    try {
      await post(`/clips/${clip.id}/accept`);
      const done = clip.sentence;
      setClip(null);
      setPhase("idle");
      setIndex((at) => nextIndex(lines, at + 1, done));
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  }, [clip, blocked, lines, nextIndex, refresh]);

  const listen = useCallback(() => {
    if (!audio.current) return;
    audio.current.currentTime = 0;
    void audio.current.play();
  }, []);

  useEffect(() => {
    if (!visible || jobActive) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (event.repeat || event.ctrlKey || event.altKey || event.metaKey || target.closest("button, input, select, textarea, audio, summary")) return;
      if (event.code === "Space") {
        event.preventDefault();
        if (phase === "recording") void finish();
        else if (phase !== "saving") void begin();
      } else if (event.key === "Enter" && phase === "review") void accept();
      else if (event.key.toLowerCase() === "p") listen();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [visible, jobActive, phase, begin, finish, accept, listen]);

  // ボタンにフォーカスが残るとキー操作が効かないので、操作後に外す。
  const press = (action: () => unknown) => (event: React.MouseEvent<HTMLButtonElement>) => {
    if (event.detail > 0) event.currentTarget.blur();
    void action();
  };

  const playable = clip ?? saved;
  const decibel = level > 0 ? Math.max(-60, 20 * Math.log10(level)) : -60;

  return (
    <div className="learn">
      <section aria-labelledby="record-title">
        <div className="row spread">
          <h2 id="record-title">録音</h2>
          <div className="segments" role="group" aria-label="録音する言語">
            <button aria-pressed={language === "ja"} onClick={() => go(nextIndex(scripts.ja, 0), "ja")}>日本語</button>
            <button aria-pressed={language === "en"} onClick={() => go(nextIndex(scripts.en, 0), "en")}>English（任意）</button>
          </div>
        </div>

        <div className={`prompt ${phase === "recording" ? "live" : ""}`}>
          <div className="row spread muted">
            <span>{lines.length ? `${index + 1} / ${lines.length}` : ""}{saved && !clip ? "　採用済み" : ""}</span>
            <span className="row">
              <button className="quiet" disabled={index === 0 || phase === "recording" || phase === "saving"} onClick={press(() => go(index - 1))}>前の文</button>
              <button className="quiet" disabled={index >= lines.length - 1 || phase === "recording" || phase === "saving"} onClick={press(() => go(index + 1))}>次の文</button>
            </span>
          </div>
          <p className="sentence" lang={language}>{sentence}</p>
          <div className="meter" role="meter" aria-label="入力音量" aria-valuemin={-60} aria-valuemax={0} aria-valuenow={Math.round(decibel)}>
            <div className={decibel > -1 ? "hot" : ""} style={{ width: `${((decibel + 60) / 60) * 100}%` }} />
          </div>
        </div>

        <div className="row controls">
          {phase === "recording"
            ? <button className="primary stop" onClick={press(finish)}>録音を止める</button>
            : <button className={phase === "review" && !blocked ? "" : "primary"} disabled={jobActive || phase === "saving" || !sentence} onClick={press(begin)}>
                {!ready ? "マイクを使う" : phase === "review" || saved ? "録り直す" : "録音する"}
              </button>}
          <button disabled={!playable || phase === "recording" || phase === "saving"} onClick={press(listen)}>試聴</button>
          <button className={phase === "review" && !blocked ? "primary" : ""} disabled={phase !== "review" || blocked} onClick={press(accept)}>採用して次へ</button>
        </div>
        {playable && <audio ref={audio} src={`/api/clips/${playable.id}/audio`} preload="auto" />}

        <div aria-live="polite">
          {jobActive && phase === "idle" && <p className="notice">学習中は録音できません。学習を停止すると録音に戻れ、あとで続きから再開できます。</p>}
          {phase === "saving" && <p className="notice">録音を確認しています。</p>}
          {clip?.issues.map((issue) => <p key={issue.text} className={`notice ${issue.level}`}>{issue.text}</p>)}
          {phase === "review" && clip?.issues.length === 0 && <p className="notice good">音量と雑音に問題はありません。試聴して、文のとおりなら採用してください。</p>}
          {error && <p className="notice error" role="alert">{error}</p>}
        </div>

        <div className="row spread foot">
          <label>マイク
            <select value={deviceId} disabled={!ready || phase === "recording"} onChange={(e) => openMicrophone(e.target.value)}>
              {devices.length === 0 && <option value="">未接続</option>}
              {devices.map((d) => <option key={d.deviceId} value={d.deviceId}>{d.label}</option>)}
            </select>
          </label>
          <span className="muted"><kbd>Space</kbd> 録音・停止　<kbd>P</kbd> 試聴　<kbd>Enter</kbd> 採用</span>
        </div>
      </section>

      <aside>
        <h2>採用した録音</h2>
        <p className="amount">{minutes(seconds("ja"))}<span className="muted">　目安 12分</span></p>
        <progress max={TARGET_SECONDS} value={Math.min(TARGET_SECONDS, seconds("ja"))} aria-label="日本語の録音時間" />
        <p className="muted">日本語 {state.clips.filter((c) => c.language === "ja").length}文、英語 {state.clips.filter((c) => c.language === "en").length}文（{minutes(seconds("en"))}）</p>
        <Training state={state} refresh={refresh} />
      </aside>
    </div>
  );
}
