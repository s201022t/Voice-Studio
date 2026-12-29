import { useRef, useState } from "react";
import { post, type Language, type Profile } from "./api";

const NAMES: Record<Language, string> = { ja: "日本語", en: "英語" };

/** 自動評価では決めきれない自然さを、どちらの声かを伏せて本人が選ぶ。 */
export function Compare({ profile, refresh }: { profile: Profile; refresh: () => Promise<void> }) {
  const [open, setOpen] = useState<Language | null>(null);
  const [heard, setHeard] = useState({ a: false, b: false });
  const [error, setError] = useState("");
  const audio = useRef<HTMLAudioElement>(null);
  const languages = (["ja", "en"] as const).filter((lang) => profile.comparison[lang]);
  const current = open ? profile.comparison[open] : undefined;
  const index = current?.trials.findIndex((t) => !t.answered) ?? -1;
  const trial = index >= 0 ? current!.trials[index] : undefined;

  const play = (side: "a" | "b") => {
    if (!audio.current || !trial) return;
    audio.current.src = `/api/compare/${trial.id}/${side}`;
    audio.current.play().then(() => setHeard((h) => ({ ...h, [side]: true }))).catch(() => setError("再生できませんでした。"));
  };
  const act = async (path: string, body?: unknown) => {
    setError("");
    audio.current?.pause();
    try {
      await post(path, body);
      setHeard({ a: false, b: false });
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  if (languages.length === 0) return null;
  return (
    <div className="compare">
      <h3>聞き比べ</h3>
      {languages.map((lang) => {
        const { trials, result, rival_variant } = profile.comparison[lang]!;
        if (result) {
          const switchable = rival_variant && result.rival > result.chosen;
          return (
            <div key={lang}>
              <p>{NAMES[lang]}　現在の声 {result.chosen}、もう一方 {result.rival}、同じ {result.same}</p>
              {switchable && <button onClick={() => act(`/voices/${lang}/swap`)}>{rival_variant === "tuned" ? "学習後の声に切り替える" : "学習前の声に切り替える"}</button>}
            </div>
          );
        }
        if (open === lang) return null;
        const done = trials.filter((t) => t.answered).length;
        return <button key={lang} onClick={() => { setOpen(lang); setHeard({ a: false, b: false }); }}>{NAMES[lang]}を聞き比べる（{done ? `${done} / ${trials.length}` : `${trials.length}文`}）</button>;
      })}
      {trial && (
        <div className="trial">
          <p lang={open!}>{trial.text}</p>
          <div className="row">
            <button onClick={() => play("a")}>Aを聞く</button>
            <button onClick={() => play("b")}>Bを聞く</button>
            <span className="muted">{index + 1} / {current!.trials.length}</span>
          </div>
          <p>自分の声として自然なのは</p>
          <div className="row">
            {([["a", "A"], ["b", "B"], ["same", "同じ"]] as const).map(([choice, label]) => (
              <button key={choice} disabled={!heard.a || !heard.b} onClick={() => act(`/compare/${trial.id}`, { choice })}>{label}</button>
            ))}
          </div>
        </div>
      )}
      <audio ref={audio} />
      {error && <p className="notice error" role="alert">{error}</p>}
    </div>
  );
}
