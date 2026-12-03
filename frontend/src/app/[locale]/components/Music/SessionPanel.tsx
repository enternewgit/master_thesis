"use client";
// Start / end an experiment session (backend /sessions, PostgreSQL).
// While a session is running, RealtimeEmotion reconnects and tags its EEG stream
// with the session id, so the raw recording and every online V/A estimate are
// stored under that session (docs/db/design.md).
import { useEffect, useState } from "react";
import { useAtom } from "jotai";
import { rawDataAtom, sessionAtom } from "../museClientAtom";
import { getApiBase } from "@/lib/apiBase";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

type SessionRow = { id: string; status: string; started_at: string; is_test: boolean; condition: string | null };

export default function SessionPanel() {
  const [session, setSession] = useAtom(sessionAtom);
  const [rawData] = useAtom(rawDataAtom);
  const [participant, setParticipant] = useState("");
  const [condition, setCondition] = useState("");
  const [mode, setMode] = useState<"live" | "feedback">("live");
  const [isTest, setIsTest] = useState(true);
  const [memo, setMemo] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(Date.now());

  // Restore a session that is still running on the backend (e.g. after a page reload).
  useEffect(() => {
    fetch(`${getApiBase()}/sessions/running`)
      .then((r) => (r.ok ? r.json() : null))
      .then((row: SessionRow | null) => {
        if (row && row.id) setSession({ id: row.id, startedAt: Date.parse(row.started_at), isTest: row.is_test });
      })
      .catch(() => {});
  }, [setSession]);

  useEffect(() => {
    if (!session) return;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [session]);

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      const last = rawData && rawData.length > 0 ? rawData[rawData.length - 1].timestamp : null;
      const res = await fetch(`${getApiBase()}/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          participant_code: participant.trim() || null,
          is_test: isTest,
          condition: condition.trim() || null,
          generation_mode: mode,
          memo: memo.trim() || null,
          client_t0_ms: performance.now(),
          // Session time origin = newest EEG sample now (else the backend uses the first streamed sample).
          muse_t0_ms: last,
        }),
      });
      const body = await res.json();
      if (!res.ok) {
        const d = body?.detail;
        setError(typeof d === "string" ? d : d?.message ?? `HTTP ${res.status}`);
        return;
      }
      setSession({ id: body.id, startedAt: Date.parse(body.started_at), isTest: body.is_test });
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const end = async (status: "completed" | "aborted") => {
    if (!session) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`${getApiBase()}/sessions/${session.id}/end`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
      });
      if (!res.ok && res.status !== 404) {
        setError(`HTTP ${res.status}`);
        return;
      }
      setSession(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const elapsed = session ? Math.max(0, Math.floor((now - session.startedAt) / 1000)) : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 13 }}>
      <strong>Experiment Session</strong>
      {session ? (
        <>
          <div>
            running {Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, "0")}
            {session.isTest ? " (test)" : ""}
          </div>
          <div style={{ fontSize: 11, color: "#666" }}>id: {session.id}</div>
          <div style={{ display: "flex", gap: 8 }}>
            <Button disabled={busy} onClick={() => end("completed")}>End</Button>
            <Button disabled={busy} variant="outline" onClick={() => end("aborted")}>Abort</Button>
          </div>
        </>
      ) : (
        <>
          <Input placeholder="participant code (e.g. P01)" value={participant} onChange={(e) => setParticipant(e.target.value)} />
          <Input placeholder="condition (free text)" value={condition} onChange={(e) => setCondition(e.target.value)} />
          <Input placeholder="memo" value={memo} onChange={(e) => setMemo(e.target.value)} />
          <label style={{ display: "flex", gap: 8, alignItems: "center" }}>
            mode
            <select value={mode} onChange={(e) => setMode(e.target.value as "live" | "feedback")}>
              <option value="live">live</option>
              <option value="feedback">feedback</option>
            </select>
          </label>
          <label style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <input type="checkbox" checked={isTest} onChange={(e) => setIsTest(e.target.checked)} />
            test run (not a real participant session)
          </label>
          <Button disabled={busy} onClick={start}>Start session</Button>
        </>
      )}
      {error && <div style={{ color: "#c62828" }}>{error}</div>}
    </div>
  );
}
