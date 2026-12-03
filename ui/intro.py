"""One-shot animated intro overlay.

`st.html` does not execute `<script>` tags, so this is pure CSS. It is injected
once per Streamlit session: reruns never replay it, while a full browser reload
starts a new session and plays it again.

The reveal uses `clip-path` on the logo rather than SVG stroke animation, so it
still works if Streamlit rewrites the inline `<svg>` into a base64 `<img>`.
"""

import streamlit as st

from ui.styles import svg_image

# `st.html` strips inline <svg>, so the logo goes through the base64 <img> helper.
INTRO_MARK = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" fill="none"
  stroke="currentColor" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round">
  <ellipse cx="50" cy="26" rx="30" ry="11"/>
  <path d="M20 26v50c0 6.1 13.4 11 30 11s30-4.9 30-11V26"/>
  <path d="M20 50c0 6.1 13.4 11 30 11s30-4.9 30-11"/>
  <path d="M20 67c0 6.1 13.4 11 30 11s30-4.9 30-11"/>
</svg>"""

INTRO = """<style>
.db-intro, .db-intro * { box-sizing: border-box; }
.db-intro {
  position: fixed; inset: 0; z-index: 99999; display: grid; place-items: center;
  background: var(--studio-page); overflow: hidden; pointer-events: none;
  animation: dbIntroOut .5s cubic-bezier(.4,0,.2,1) 1.35s forwards;
}
.db-intro::before {
  content: ''; position: absolute; inset: -30%;
  background:
    radial-gradient(42% 42% at 32% 34%, #6654af55, transparent 70%),
    radial-gradient(38% 38% at 70% 64%, #2f6ea855, transparent 70%);
  animation: dbAurora 5s ease-in-out infinite alternate;
}
.db-intro::after {
  content: ''; position: absolute; inset: 0; opacity: .5;
  background-image: radial-gradient(#8fafea55 .8px, transparent .8px);
  background-size: 16px 16px;
  -webkit-mask-image: radial-gradient(ellipse at center, #000 10%, transparent 72%);
  mask-image: radial-gradient(ellipse at center, #000 10%, transparent 72%);
}
@keyframes dbAurora { to { transform: translate3d(4%, -3%, 0) scale(1.12); } }
@keyframes dbIntroOut { to { opacity: 0; visibility: hidden; } }

.db-intro-core { position: relative; z-index: 1; display: grid; justify-items: center; gap: .95rem; }

.db-intro-logo { position: relative; display: grid; place-items: center;
  width: clamp(88px, 17vw, 118px); aspect-ratio: 1; }
.db-intro-mark {
  width: 100%; height: 100%; display: block; overflow: visible;
  filter: drop-shadow(0 0 18px #aabeff55);
  clip-path: inset(100% 0 0 0);
  animation: dbWipe .8s cubic-bezier(.65,0,.35,1) .1s forwards,
             dbMarkIn .8s cubic-bezier(.2,.9,.25,1.1) .1s both;
}
@keyframes dbWipe { to { clip-path: inset(0 0 0 0); } }
@keyframes dbMarkIn { from { opacity: 0; transform: scale(.84); } to { opacity: 1; transform: scale(1); } }

.db-intro-scan {
  position: absolute; left: 0; right: 0; top: 0; height: 2px; pointer-events: none;
  background: linear-gradient(90deg, transparent, #aabeff 30%, #ffffff 50%, #86def3 70%, transparent);
  box-shadow: 0 0 14px #aabeffaa;
  opacity: 0;
  animation: dbScan 1s cubic-bezier(.4,0,.2,1) .12s 2 both;
}
@keyframes dbScan {
  0%   { transform: translateY(0);      opacity: 0; }
  12%  { opacity: 1; }
  88%  { opacity: 1; }
  100% { transform: translateY(clamp(88px, 17vw, 118px)); opacity: 0; }
}

.db-intro-packet { position: absolute; width: 5px; height: 5px; border-radius: 50%;
  background: var(--studio-accent); box-shadow: 0 0 9px var(--studio-accent); opacity: 0;
  animation: dbPacket 1.6s ease-in-out .7s infinite; }
.db-intro-packet:nth-child(2) { left: 24%; top: 30%; animation-delay: .8s;  background: #5ec8ff; box-shadow: 0 0 9px #5ec8ff; }
.db-intro-packet:nth-child(3) { left: 70%; top: 44%; animation-delay: 1s;   }
.db-intro-packet:nth-child(4) { left: 46%; top: 66%; animation-delay: 1.2s; background: #5ec8ff; box-shadow: 0 0 9px #5ec8ff; }
@keyframes dbPacket {
  0% { opacity: 0; transform: translateY(-10px) scale(.6); }
  40% { opacity: 1; transform: translateY(0) scale(1); }
  100% { opacity: 0; transform: translateY(14px) scale(.6); }
}

.db-intro-word {
  font: 800 clamp(1.9rem, 5.6vw, 2.9rem)/1 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  letter-spacing: -.045em; color: #eff6ff; position: relative; overflow: hidden;
  padding: 0 .3rem .12rem;
  animation: dbWordIn .6s cubic-bezier(.2,.9,.25,1) .35s both;
}
.db-intro-word em { font-style: normal; color: var(--studio-accent); }
.db-intro-word::after {
  content: ''; position: absolute; inset: 0;
  background: linear-gradient(100deg, transparent 34%, #ffffff3d 47%, #ffffff6e 50%, #ffffff3d 53%, transparent 66%);
  transform: translateX(-130%); animation: dbSweep 1.05s ease .6s both;
}
@keyframes dbWordIn { from { opacity: 0; transform: translateY(12px); } }
@keyframes dbSweep { to { transform: translateX(130%); } }

.db-intro-sub {
  font: 600 .68rem/1 'Cascadia Code', 'SFMono-Regular', Consolas, monospace;
  letter-spacing: .34em; color: #8ea7c2; text-transform: uppercase;
  animation: dbWordIn .6s ease .52s both;
}
.db-intro-bar {
  width: clamp(140px, 34vw, 208px); height: 3px; margin-top: .4rem;
  background: #17263a; border-radius: 99px; overflow: hidden;
  animation: dbWordIn .5s ease .55s both;
}
.db-intro-bar i {
  display: block; height: 100%; transform-origin: left;
  background: linear-gradient(90deg, var(--studio-accent), var(--studio-cyan));
  box-shadow: 0 0 12px #aabeffaa;
  animation: dbFill 1.05s cubic-bezier(.35,.1,.25,1) .4s both;
}
@keyframes dbFill { from { transform: scaleX(0); } to { transform: scaleX(1); } }

@media (prefers-reduced-motion: reduce) {
  .db-intro { animation: dbIntroOut .01s linear .05s forwards; }
  .db-intro *, .db-intro::before, .db-intro::after { animation: none !important; clip-path: none !important; }
}
</style>
<div class="db-intro" aria-hidden="true">
  <div class="db-intro-core">
    <div class="db-intro-logo">
      __LOGO__
      <span class="db-intro-scan"></span>
      <i class="db-intro-packet"></i><i class="db-intro-packet"></i><i class="db-intro-packet"></i>
    </div>
    <div class="db-intro-word">DB&nbsp;<em>Agent</em></div>
    <div class="db-intro-sub">SQL Workspace</div>
    <div class="db-intro-bar"><i></i></div>
  </div>
</div>"""


def play_intro() -> None:
    """Inject the intro exactly once per Streamlit session."""
    # Keep the header and workspace at the same element positions on the first rerun.
    slot = st.empty()
    if "intro_played" in st.session_state:
        return
    st.session_state.intro_played = True
    slot.html(INTRO.replace("__LOGO__", svg_image(INTRO_MARK, "db-intro-mark")))
