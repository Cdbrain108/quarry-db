import { useEffectEvent, useLayoutEffect, useRef, useState } from 'react';

const layers = [];

export function useWorkspaceLayer(open, onDismiss, modal = false) {
  const dismiss = useEffectEvent(onDismiss);
  useLayoutEffect(() => {
    if (!open) return;
    const layer = { dismiss, modal };
    layers.push(layer);
    return () => layers.splice(layers.indexOf(layer), 1);
  }, [open, modal]);
}

function dismissTopLayer() {
  const top = layers.findLast(layer => layer.modal) ?? layers.at(-1);
  if (top) top.dismiss();
  return Boolean(top);
}

function readPage() {
  return { path: location.pathname, sample: new URLSearchParams(location.search).get('sample') === '1' };
}

function enterWorkspace(url, direct = false) {
  const key = globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2);
  const nav = window.navigation;
  const prior = nav?.entries()[nav.currentEntry.index - 1];
  const knownPriorPage = Boolean(document.referrer || (prior?.url && prior.url !== 'about:blank'));
  history.replaceState({ ...history.state, quarryReturnFor: key }, '');
  history.pushState({ quarryWorkspaceKey: key }, '', url);
  // A directly opened URL needs one same-document entry to receive Back.
  if (direct && knownPriorPage && history.length > 2) {
    history.replaceState({ ...history.state, hasPriorPage: true }, '');
  }
}

function acceptsBackspace(target) {
  if (target?.isContentEditable) return true;
  if (target?.disabled || target?.readOnly) return false;
  if (target instanceof HTMLTextAreaElement) return true;
  return target instanceof HTMLInputElement &&
    !['button', 'checkbox', 'color', 'file', 'hidden', 'image', 'radio', 'range', 'reset', 'submit'].includes(target.type);
}

export function useWorkspaceNavigation() {
  const [page, setPage] = useState(readPage);
  const [leaveIntent, setLeaveIntent] = useState(null);
  const entry = useRef(null);
  const restoring = useRef(null);
  const confirmed = useRef(false);

  useLayoutEffect(() => {
    if (location.pathname === '/workspace' && !history.state?.quarryWorkspaceKey) {
      enterWorkspace(location.href, true);
    }
    entry.current = history.state;

    function onPop(event) {
      const key = entry.current?.quarryWorkspaceKey;
      if (key && event.state?.quarryReturnFor === key) {
        if (!confirmed.current) {
          restoring.current = location.pathname === '/workspace' && entry.current.hasPriorPage ? 'previous' : 'back';
          history.forward();
          return;
        }
        if (location.pathname === '/workspace') history.replaceState(event.state, '', '/');
      } else if (restoring.current && event.state?.quarryWorkspaceKey === key) {
        const intent = restoring.current;
        restoring.current = null;
        if (!dismissTopLayer()) setLeaveIntent(intent);
        return;
      }
      restoring.current = null;
      confirmed.current = false;
      entry.current = history.state;
      setLeaveIntent(null);
      setPage(readPage());
    }

    function onKey(event) {
      if (location.pathname !== '/workspace' || event.defaultPrevented || event.isComposing) return;
      if (event.key === 'Backspace' && !acceptsBackspace(event.composedPath()[0])) event.preventDefault();
      if (event.key === 'Escape' && !document.querySelector('dialog[open]') && dismissTopLayer()) event.preventDefault();
    }

    window.addEventListener('popstate', onPop);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('popstate', onPop);
      window.removeEventListener('keydown', onKey);
    };
  }, []);

  function navigate(destination) {
    if (page.path === '/workspace' && destination === '/') {
      setLeaveIntent('home');
      return;
    }
    if (destination.startsWith('/workspace')) enterWorkspace(destination);
    else if (location.pathname + location.search + location.hash !== destination) history.pushState(null, '', destination);
    entry.current = history.state;
    setPage(readPage());
  }

  function leave() {
    if (!leaveIntent || confirmed.current) return;
    confirmed.current = true;
    history.go(leaveIntent === 'previous' ? -2 : -1);
  }

  return { page, navigate, leaveIntent, stay: () => setLeaveIntent(null), leave };
}
