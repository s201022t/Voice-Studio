import { useState } from "react";
import { post, type State } from "./api";

const STAGES: Record<string, string> = {
  check: "録音と文の一致を確認",
  features: "声の特徴を抽出",
  gpt: "読み方と抑揚を学習",
  sovits: "声質を学習",
  evaluate: "学習前と聞き比べて評価",
};
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export function Training({ state, refresh }: { state: State; refresh: () => Promise<void> }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const { job, profile, clips } = state;
  const running = ["queued", "running", "stopping"].includes(job?.status ?? "");
  const resumable = job?.status === "stopped" || job?.status === "failed";
  const missing = Math.max(0, 12 - clips.length);
  const mismatched = clips.filter((c) => c.mismatch);
  const act = async (path: string) => {
    setBusy(true);
    setError("");
    try {
      await post(`/training/${path}`);
    } catch (e) {
      setError((e as Error).message);
    }
    await refresh();
    setBusy(false);
  };
  const p = job?.progress ?? {};
  // 残り時間は、この段で実測した速さからだけ出す。
  const elapsed = p.stage_started ? Date.now() / 1000 - p.stage_started : 0;
  const remaining = p.sec && p.step && p.steps && p.ran && p.ran >= 10 ? ((p.steps - p.step) * p.sec) / p.ran : null;

  return (
    <div className="training">
      <h2>学習</h2>
      {running && (
        <div aria-live="polite">
          <p><strong>{job!.status === "stopping" ? "途中経過を保存して停止しています" : STAGES[p.stage ?? "check"]}</strong><span className="muted">　{(p.stage_index ?? 0) + 1} / {p.stage_count ?? 5}</span></p>
          {p.step && p.steps ? <progress max={p.steps} value={p.step} aria-label="この段の進み具合" /> : <progress aria-label="準備中" />}
          <p className="muted">
            {p.step && p.steps ? `${p.step} / ${p.steps}` : "モデルを読み込んでいます"}
            {remaining !== null ? `　この段の残り 約${Math.max(1, Math.round(remaining / 60))}分` : elapsed > 5 ? `　経過 ${Math.floor(elapsed / 60)}分${Math.floor(elapsed % 60)}秒` : ""}
          </p>
        </div>
      )}
      {!running && job?.error && <p className={`notice ${job.status === "failed" ? "error" : ""}`}>{job.error}</p>}
      {!running && job?.status === "stopped" && !job.error && <p className="notice">学習を停止しました。続きから再開できます。</p>}
      <div className="row">
        {running
          ? <button disabled={busy || job!.status === "stopping"} onClick={() => act("stop")}>停止</button>
          : <>
              {resumable && <button className="primary" disabled={busy} onClick={() => act("resume")}>続きから再開</button>}
              <button className={!resumable && missing === 0 && profile === null ? "primary" : ""} disabled={busy || missing > 0} onClick={() => act("start")}>
                {resumable || profile ? "最初から学習" : "学習を開始"}
              </button>
            </>}
      </div>
      {!running && missing > 0 && <p className="muted">あと{missing}文を採用すると学習できます。多いほど本人の声に近づきます。</p>}
      {error && <p className="notice error" role="alert">{error}</p>}
      {mismatched.length > 0 && (
        <details>
          <summary>文と違って聞こえる録音 {mismatched.length}件（学習から除外）</summary>
          <ul>{mismatched.map((c) => <li key={c.id}>{c.sentence}<br /><span className="muted">聞き取り結果: {c.asr || "（なし）"}</span></li>)}</ul>
        </details>
      )}
      {profile && (
        <div className="result">
          <h2>現在の声</h2>
          <p>{new Date(profile.created * 1000).toLocaleString("ja-JP", { dateStyle: "medium", timeStyle: "short" })}に作成、録音 {profile.clips}文を使用</p>
          {(["ja", "en"] as const).filter((lang) => profile.variants[lang] === "base").map((lang) => (
            <p key={lang} className="notice">{lang === "ja" ? "日本語" : "英語"}は学習後の声が学習前を上回らなかったため、学習前のモデルで録音の声をまねています。録音を増やすと改善する可能性があります。</p>
          ))}
          <details>
            <summary>自動評価の詳細</summary>
            <table>
              <thead><tr><th scope="col" /><th scope="col">学習前</th><th scope="col">学習後</th></tr></thead>
              <tbody>
                {(["ja", "en"] as const).flatMap((lang) => {
                  const name = lang === "ja" ? "日本語" : "英語";
                  return [
                    <tr key={`${lang}s`}><th scope="row">{name} 声の類似度</th><td>{profile.metrics.base[lang].similarity.toFixed(3)}</td><td>{profile.metrics.tuned[lang].similarity.toFixed(3)}</td></tr>,
                    <tr key={`${lang}e`}><th scope="row">{name} 聞き取り誤り</th><td>{percent(profile.metrics.base[lang].error)}</td><td>{percent(profile.metrics.tuned[lang].error)}</td></tr>,
                  ];
                })}
              </tbody>
            </table>
            <p className="muted">自然さは自動では測れません。読み上げ画面で聞いて確かめてください。</p>
          </details>
        </div>
      )}
    </div>
  );
}
