import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { api } from './api.js';

export function useTurnActivity(session, onSettled, onConnectionIssue) {
  const id = session?.id;
  const busy = Boolean(session?.busy);
  const [progress, setProgress] = useState(null);
  const [cancelling, setCancelling] = useState(false);
  const [reconnecting, setReconnecting] = useState(false);
  const cancelRequest = useRef(null);
  const settle = useEffectEvent(onSettled);
  const reportIssue = useEffectEvent(onConnectionIssue);

  useEffect(() => {
    if (!id || !busy) return;
    const controller = new AbortController();
    const options = { id, signal: controller.signal, timeoutMs: 8000 };
    let timer;
    let inFlight = false;
    let polls = 0;
    let failures = 0;
    setProgress(null);
    setCancelling(false);
    setReconnecting(false);

    async function check() {
      if (inFlight || controller.signal.aborted) return;
      inFlight = true;
      let delay;
      try {
        const update = await api('/session/activity?include_session=true', options);
        if (controller.signal.aborted) return;
        if (failures >= 3) reportIssue(null);
        if (failures) setReconnecting(false);
        failures = 0;
        if (update.busy) {
          setProgress(update);
          delay = polls++ < 2 ? 180 : 500;
        } else {
          // Accept activity-only responses from older local servers.
          const value = update.session ?? await api('/session', options);
          if (!controller.signal.aborted) settle(value);
        }
      } catch (failure) {
        if (controller.signal.aborted) return;
        if (failure.status === 404 || failure.status === 403) {
          reportIssue(failure);
          return;
        }
        failures += 1;
        setReconnecting(true);
        if (failures === 3) reportIssue(failure);
        delay = Math.min(500 * 2 ** failures, 5000);
      } finally {
        inFlight = false;
        if (delay && !controller.signal.aborted) {
          timer = window.setTimeout(check, document.hidden ? Math.max(delay, 2000) : delay);
        }
      }
    }

    function onVisible() {
      if (!document.hidden && !inFlight) {
        window.clearTimeout(timer);
        check();
      }
    }

    timer = window.setTimeout(check, 80);
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      controller.abort();
      cancelRequest.current?.abort();
      cancelRequest.current = null;
      window.clearTimeout(timer);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [id, busy]);

  async function cancel() {
    if (!id || !busy || cancelRequest.current) return;
    const controller = new AbortController();
    cancelRequest.current = controller;
    setCancelling(true);
    try {
      const value = await api('/session/cancel', { id, method: 'POST', signal: controller.signal, timeoutMs: 8000 });
      if (!controller.signal.aborted && !value.busy) onSettled(value);
    } catch (failure) {
      if (!controller.signal.aborted) {
        cancelRequest.current = null;
        setCancelling(false);
        onConnectionIssue(failure);
      }
    }
  }

  return { activity: busy && progress ? progress : session, cancel, cancelling: busy && cancelling, reconnecting: busy && reconnecting };
}
