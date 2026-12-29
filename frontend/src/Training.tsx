import { useState } from "react";
import { post, type State } from "./api";
import { Compare } from "./Compare";

const STAGES: Record<string, string> = {
  check: "録音と文の一致を確認",
  features: "声の特徴を抽出",
  gpt: "読み方と抑揚を学習",
  sovits: "声質を学習",
  reader: "話し方を学習",
  optimize: "自動改善（組み合わせを試して比較）",
};
const clock = (seconds: number) => (seconds >= 3600 ? `${Math.floor(seconds / 3600)}時間${Math.floor((seconds % 3600) / 60)}分` : `${Math.floor(seconds / 60)}分`);
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export function Training({ state, refresh }: { state: State; refresh: () => Promise<void> }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const { job, profile, clips } = state;
  const running = ["queued", "running", "stopping"].includes(job?.status ?? "");
  const resumable = job?.status === "stopped" || job?.status === "failed";
  const missing = Math.max(0, 12 - clips.length);
  const mismatched = clips.filter((c) => c.mismatch);
  const [finishing, setFinishing] = useState(false);
  const [minutes, setMinutes] = useState(120);
  const act = async (path: string, body?: unknown) => {
    setBusy(true);
    setError("");
    try {
      await post(`/training/${path}`, body);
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
          <p><strong>{job!.status === "stopping" ? "途中経過を保存して停止しています" : STAGES[p.stage ?? "check"]}</strong><span className="muted">　{(p.stage_index ?? 0) + 1} / {p.stage_count ?? 6}</span></p>
          {p.stage === "optimize" ? (
            <>
              {p.budget ? <progress max={p.budget} value={Math.min(p.budget, p.elapsed ?? 0)} aria-label="使った時間" /> : <progress aria-label="準備中" />}
              <p className="muted">
                {p.tried && p.budget && (p.elapsed ?? 0) >= p.budget ? `${p.tried}通りを試しました。上限になったので、最後の確認をしています（15分ほど）` : p.tried ? `${p.tried}通りを試しました　${clock(p.elapsed ?? 0)} / 上限${clock(p.budget ?? 0)}` : "モデルを読み込んでいます"}
              </p>
              {p.best && Object.keys(p.best).length > 0 && (
                <p className="muted">いまの最良　日本語 {p.best.ja?.toFixed(3) ?? "－"}　英語 {p.best.en?.toFixed(3) ?? "－"}（声の類似度）</p>
              )}
            </>
          ) : (
            <>
              {p.step && p.steps ? <progress max={p.steps} value={p.step} aria-label="この段の進み具合" /> : <progress aria-label="準備中" />}
              <p className="muted">
                {p.step && p.steps ? `${p.step} / ${p.steps}` : "モデルを読み込んでいます"}
                {remaining !== null ? `　この段の残り 約${Math.max(1, Math.round(remaining / 60))}分` : elapsed > 5 ? `　経過 ${Math.floor(elapsed / 60)}分${Math.floor(elapsed % 60)}秒` : ""}
              </p>
            </>
          )}
        </div>
      )}
      {!running && job?.error && <p className={`notice ${job.status === "failed" ? "error" : ""}`}>{job.error}</p>}
      {!running && job?.status === "stopped" && !job.error && <p className="notice">学習を停止しました。続きから再開できます。</p>}
      <div className="row">
        {running
          ? <>
              <button disabled={busy || job!.status === "stopping"} onClick={() => act("stop")}>停止</button>
              {p.stage === "optimize" && !!p.best && Object.keys(p.best).length > 0 && (
                <button disabled={busy || finishing || job!.status === "stopping"} onClick={() => { setFinishing(true); void act("finish"); }}>{finishing ? "仕上げています" : "今の結果で仕上げる"}</button>
              )}
            </>
          : <>
              {resumable && <button className="primary" disabled={busy} onClick={() => { setFinishing(false); void act("resume"); }}>続きから再開</button>}
              <button className={!resumable && missing === 0 && profile === null ? "primary" : ""} disabled={busy || missing > 0} onClick={() => { setFinishing(false); void act("start", { minutes }); }}>
                {resumable || profile ? "最初から学習" : "学習を開始"}
              </button>
            </>}
      </div>
      {!running && missing === 0 && (
        <label>自動改善の上限
          <select value={minutes} onChange={(e) => setMinutes(Number(e.target.value))}>
            <option value={30}>30分</option>
            <option value={120}>2時間</option>
            <option value={360}>6時間（就寝中など）</option>
          </select>
          <span className="muted">このあと、最後の確認に15分ほどかかります</span>
        </label>
      )}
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
            <p key={lang} className="notice">{lang === "ja" ? "日本語" : "英語"}は学習後の声が基準を上回らなかったため、学習前のモデルで録音の声をまねています。</p>
          ))}
          <Compare profile={profile} refresh={refresh} />
          {profile.metrics && (
            <details>
              <summary>自動評価の詳細</summary>
              <table>
                <thead><tr><th scope="col" /><th scope="col">学習前</th><th scope="col">現在の声</th></tr></thead>
                <tbody>
                  {(["ja", "en"] as const).flatMap((lang) => {
                    const name = lang === "ja" ? "日本語" : "英語";
                    const { base, chosen } = profile.metrics!;
                    return [
                      <tr key={`${lang}s`}><th scope="row">{name} 声の類似度</th><td>{base[lang].similarity.toFixed(3)}</td><td>{chosen[lang].similarity.toFixed(3)}</td></tr>,
                      <tr key={`${lang}e`}><th scope="row">{name} 聞き取り誤り</th><td>{percent(base[lang].error)}</td><td>{percent(chosen[lang].error)}</td></tr>,
                      ...(chosen[lang].prosody != null && base[lang].prosody != null
                        ? [<tr key={`${lang}p`}><th scope="row">{name} 抑揚の近さ</th><td>{base[lang].prosody!.toFixed(3)}</td><td>{chosen[lang].prosody!.toFixed(3)}</td></tr>]
                        : []),
                    ];
                  })}
                </tbody>
              </table>
              <p className="muted">選ぶときに使っていない文での値です。抑揚の近さは、同じ文を読んだ本人の録音との比較です。自然に聞こえるかは、聞き比べで確かめてください。</p>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
