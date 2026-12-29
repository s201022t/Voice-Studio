import { StrictMode, useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, type State } from "./api";
import { Learn } from "./Learn";
import { Read } from "./Read";
import "./style.css";

function App() {
  const [tab, setTab] = useState<"learn" | "read">(location.hash === "#read" ? "read" : "learn");
  const [state, setState] = useState<State | null>(null);
  const [error, setError] = useState("");
  const refresh = useCallback(async () => {
    try {
      setState(await api<State>("/state"));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);
  const active = ["queued", "running", "stopping"].includes(state?.job?.status ?? "");
  useEffect(() => {
    void refresh();
    const timer = setInterval(refresh, active ? 2000 : 8000);
    return () => clearInterval(timer);
  }, [refresh, active]);
  const open = (next: "learn" | "read") => {
    history.replaceState(null, "", `#${next}`);
    setTab(next);
  };
  return (
    <>
      <header>
        <h1>Voice Studio</h1>
        <nav aria-label="画面">
          <button aria-current={tab === "learn" ? "page" : undefined} onClick={() => open("learn")}>声の学習</button>
          <button aria-current={tab === "read" ? "page" : undefined} onClick={() => open("read")}>読み上げ</button>
        </nav>
      </header>
      {error && <p className="notice error banner" role="alert">{error}</p>}
      {state?.notice && <p className="notice warning banner" role="status">{state.notice}</p>}
      {state && (
        <main>
          <div hidden={tab !== "learn"}><Learn state={state} refresh={refresh} visible={tab === "learn"} /></div>
          <div hidden={tab !== "read"}><Read state={state} openLearn={() => open("learn")} visible={tab === "read"} /></div>
        </main>
      )}
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
