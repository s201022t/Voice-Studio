import { useEffect, useRef, useState } from "react";
import type { Speech } from "./api";

/**
 * できた文から順に、切れ目なく再生する。全体ができたら、文と文の間で通常のプレーヤーへ引き継ぐ。
 * takeover は、引き継ぐ位置（秒）を受け取る。
 */
export function useLive(speech: Speech | null, takeover: (at: number, playing: boolean) => void) {
  const context = useRef<AudioContext | null>(null);
  const play = useRef({ id: "", loading: 0, end: 0, starts: [] as { clock: number; at: number }[], at: 0, handed: false });
  const [playing, setPlaying] = useState(false);
  const [paused, setPaused] = useState(false);
  const hand = useRef(takeover);
  hand.current = takeover;

  const stop = () => {
    const old = context.current;
    context.current = null;
    setPlaying(false);
    setPaused(false);
    if (old) void old.close().catch(() => undefined);
  };

  /** ボタンを押した時点で呼ぶ。操作に続けて用意しないと、ブラウザが音を出させない。 */
  const prepare = () => {
    stop();
    context.current = new AudioContext();
    play.current = { id: "", loading: 0, end: 0, starts: [], at: 0, handed: false };
  };

  const id = speech?.id ?? "";
  const count = speech?.parts?.length ?? 0;
  const status = speech?.status;

  useEffect(() => {
    const now = context.current;
    if (!now || !id || status === "failed" || status === "canceled") return;
    const state = play.current;
    state.id = id;
    const load = async () => {
      while (state.loading < count) {
        const index = state.loading++;
        const response = await fetch(`/api/speech/${id}/part/${index}`);
        if (!response.ok) throw new Error();
        const sound = await now.decodeAudioData(await response.arrayBuffer());
        if (context.current !== now) return;
        const source = now.createBufferSource();
        source.buffer = sound;
        source.connect(now.destination);
        const clock = Math.max(now.currentTime + 0.05, state.end);
        source.start(clock);
        state.starts.push({ clock, at: state.at });
        state.at += sound.duration;
        state.end = clock + sound.duration;
        setPlaying(true);
      }
    };
    // 読めなかった部分があれば先行再生だけをやめる。全体ができれば通常どおり再生できる。
    void load().catch(() => { if (context.current === now) stop(); });
  }, [id, count, status]);

  useEffect(() => {
    if (status === "failed" || status === "canceled") return stop();
    if (status !== "done") return;
    const now = context.current;
    if (!now) return hand.current(0, true);
    const timer = setInterval(() => {
      const state = play.current;
      if (context.current !== now) return clearInterval(timer);
      if (now.state === "suspended" && state.starts.length) {
        const current = [...state.starts].reverse().find((s) => s.clock <= now.currentTime) ?? state.starts[0];
        clearInterval(timer);
        stop();
        return hand.current(current.at + Math.max(0, now.currentTime - current.clock), false);
      }
      if (state.starts.length < count) return;
      const next = state.starts.find((s) => s.clock > now.currentTime);
      if (next && next.clock - now.currentTime > 0.06) return;
      if (!next && now.currentTime < state.end) return;
      clearInterval(timer);
      stop();
      if (next) hand.current(next.at, true);
      else hand.current(0, false);
    }, 20);
    return () => clearInterval(timer);
  }, [id, status]);

  useEffect(() => stop, []);

  const toggle = () => {
    const now = context.current;
    if (!now) return;
    if (paused) void now.resume(); else void now.suspend();
    setPaused(!paused);
  };
  return { playing, paused, prepare, stop, toggle };
}
