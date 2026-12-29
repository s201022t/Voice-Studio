import { useEffect, useRef, useState } from "react";
import { api, post, type Language, type Speech, type State } from "./api";
import { useLive } from "./live";

const LIMIT = 3000;

export function Read({ state, openLearn, visible }: { state: State; openLearn: () => void; visible: boolean }) {
  const [text, setText] = useState(() => localStorage.getItem("draft") ?? "");
  const [language, setLanguage] = useState<Language>("ja");
  const [speech, setSpeech] = useState<Speech | null>(null);
  const [error, setError] = useState("");
  const [now, setNow] = useState(Date.now());
  const audio = useRef<HTMLAudioElement>(null);
  const running = speech?.status === "running";
  const training = ["queued", "running", "stopping"].includes(state.job?.status ?? "");
  const id = speech?.id;

  useEffect(() => localStorage.setItem("draft", text), [text]);
  useEffect(() => {
    if (!running || !id) return;
    const timer = setInterval(async () => {
      setNow(Date.now());
      try {
        const next = await api<Speech>(`/speech/${id}`);
        setSpeech(next);
        if (next.status === "failed") setError(next.error ?? "生成に失敗しました。");
      } catch (e) {
        setError((e as Error).message);
        setSpeech(null);
      }
    }, 250);
    return () => clearInterval(timer);
  }, [running, id]);
  const live = useLive(speech, (at, playing) => {
    const player = audio.current;
    if (!player) return;
    player.currentTime = at;
    if (playing) void player.play().catch(() => undefined);
  });

  const usable = visible && !training && state.profile !== null;
  useEffect(() => {
    if (usable) void post("/engine/warm").catch(() => undefined);
  }, [usable, state.profile?.id]);

  const generate = async () => {
    if (running || !text.trim() || text.length > LIMIT) return;
    setError("");
    audio.current?.pause();
    live.prepare();
    try {
      setNow(Date.now());
      setSpeech(await post<Speech>("/speech", { text, language }));
    } catch (e) {
      live.stop();
      setError((e as Error).message);
    }
  };

  if (!state.profile)
    return (
      <div className="read empty">
        <h2>まだ声の学習が終わっていません</h2>
        <p>「声の学習」で文を読んで録音し、学習を終えると、自分の声で読み上げられるようになります。</p>
        <button className="primary" onClick={openLearn}>声の学習へ</button>
      </div>
    );

  const elapsed = speech ? Math.max(0, Math.floor(now / 1000 - speech.started)) : 0;
  return (
    <div className="read">
      <div className="row spread">
        <div className="segments" role="group" aria-label="読み上げる言語">
          <button aria-pressed={language === "ja"} disabled={running} onClick={() => setLanguage("ja")}>日本語</button>
          <button aria-pressed={language === "en"} disabled={running} onClick={() => setLanguage("en")}>English</button>
        </div>
        <span className={text.length > LIMIT ? "over" : "muted"}>{text.length} / {LIMIT}文字</span>
      </div>
      <textarea
        aria-label="読み上げる文章" lang={language} value={text} spellCheck={language === "en"}
        placeholder={language === "ja" ? "読み上げたい文章を入力" : "Type the text to read aloud"}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && e.ctrlKey) void generate(); }}
      />
      <div className="row">
        {running
          ? <button onClick={() => post(`/speech/${id}/cancel`).catch((e: Error) => setError(e.message))}>取り消す</button>
          : <button className="primary" disabled={!text.trim() || text.length > LIMIT || training} onClick={generate}>音声を生成</button>}
        {live.playing && <button onClick={live.toggle}>{live.paused ? "再生を続ける" : "一時停止"}</button>}
        <span className="muted" aria-live="polite">
          {running
            ? `${speech.engine === "loading" ? "音声エンジンを準備しています（1分ほど）" : live.playing ? "できた文から再生しています。残りを生成中" : "生成しています"}　${elapsed}秒`
            : training ? "学習中は生成できません" : speech?.status === "canceled" ? "取り消しました" : state.engine === "loading" ? "音声エンジンを準備しています（1分ほど）。先に文章を入力できます" : <><kbd>Ctrl</kbd> + <kbd>Enter</kbd> でも生成できます</>}
        </span>
      </div>
      {error && <p className="notice error" role="alert">{error}</p>}
      {speech?.status === "done" && (
        <div className="player">
          <audio ref={audio} controls onPlay={live.stop} src={`/api/speech/${speech.id}/audio`} />
          <a className="button" href={`/api/speech/${speech.id}/audio`} download={`voice-${speech.language}-${new Date(speech.started * 1000).toISOString().slice(0, 19).replace(/[T:]/g, "-")}.wav`}>WAVを保存</a>
          <p className="muted" lang={speech.language}>{speech.text.length > 80 ? `${speech.text.slice(0, 80)}…` : speech.text}</p>
          {!!speech.doubtful?.length && (
            <div className="notice warning">
              <p>うまく読めていない可能性がある文があります。言い回しや漢字を変えると直ることがあります。</p>
              <ul>{speech.doubtful.map((s, i) => <li key={i}>{s}</li>)}</ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
