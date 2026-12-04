from base64 import b64encode
from functools import lru_cache
from pathlib import Path

import streamlit as st


MARK = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
  <path d="M12 2.5 20.5 7.2 12 11.5 3.5 7.2 12 2.5Z" fill="currentColor" fill-opacity=".16"/>
  <path d="M12 2.5 20.5 7.2v9.6L12 21.5 3.5 16.8V7.2L12 2.5Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
  <path d="M3.5 7.2 12 11.5l8.5-4.3M12 11.5v10" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
  <path d="M3.5 12 12 16.3 20.5 12" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round" opacity=".82"/>
</svg>"""

EXPLORER_ART = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 304 124" fill="none">
  <defs>
    <linearGradient id="face" x1="0" x2="1" y2="1" gradientUnits="objectBoundingBox">
      <stop stop-color="#28395e"/><stop offset="1" stop-color="#10192d"/>
    </linearGradient>
    <linearGradient id="rim" x1="0" x2="1" y2="1" gradientUnits="objectBoundingBox">
      <stop stop-color="#b4a3ff"/><stop offset="1" stop-color="#6ed9fb"/>
    </linearGradient>
  </defs>
  <path d="M93 47h18l20-14m45 54 20 14h21M94 91h23l12-9m46-39 15-13h21"
        stroke="#6381ab" stroke-opacity=".72" stroke-dasharray="3 4"/>
  <rect x="24" y="29" width="69" height="36" rx="9" fill="url(#face)" stroke="#455d82"/>
  <rect x="217" y="83" width="63" height="36" rx="9" fill="url(#face)" stroke="#455d82"/>
  <path d="M49 43h28m-28 8h19m174 46h23m-23 8h15" stroke="#7996c4" stroke-width="2" stroke-linecap="round"/>
  <circle cx="39" cy="47" r="3" fill="#77d4f3"/><circle cx="232" cy="101" r="3" fill="#aa99fc"/>
  <path d="M152 6c29 0 53 10 53 22v61c0 12-24 22-53 22s-53-10-53-22V28c0-12 24-22 53-22Z"
        fill="#16253b" opacity=".55" transform="translate(0 7)"/>
  <path d="M112 32v56c0 9 18 16 40 16s40-7 40-16V32" fill="url(#face)" stroke="url(#rim)" stroke-width="1.4"/>
  <path d="M112 50c0 9 18 16 40 16s40-7 40-16m-80 19c0 9 18 16 40 16s40-7 40-16" stroke="url(#rim)" opacity=".75"/>
  <ellipse cx="152" cy="32" rx="40" ry="16" fill="url(#face)" stroke="url(#rim)" stroke-width="1.4"/>
  <ellipse cx="152" cy="32" rx="25" ry="8" stroke="#9fc4f9" opacity=".35"/>
  <path d="M69 83v10m-5-5h10m158-69v13m-6.5-6.5h13" stroke="#a9a0f8" stroke-linecap="round"/>
  <circle cx="94" cy="91" r="2.5" fill="#8dbaf0"/><circle cx="211" cy="30" r="2.5" fill="#8dbaf0"/>
</svg>"""


@lru_cache(maxsize=1)
def _load_studio_css() -> str:
    return Path(__file__).with_name("studio.css").read_text(encoding="utf-8")


def apply_styles() -> None:
    st.html(f"<style>{_load_studio_css()}</style>")


def svg_image(svg: str, class_name: str = "") -> str:
    encoded = b64encode(svg.replace("currentColor", "#a2bbff").encode()).decode("ascii")
    return f'<img class="{class_name}" src="data:image/svg+xml;base64,{encoded}" alt="" aria-hidden="true">'


def brand() -> None:
    st.html(f'<div class="studio-brand"><span class="studio-brand-mark">{svg_image(MARK)}</span>'
            '<span>Quarry DB</span><span class="studio-brand-label">SQL STUDIO</span></div>')


def welcome() -> None:
    st.html(f'<section class="studio-welcome"><div class="studio-orbit">{svg_image(MARK)}</div>'
            '<div class="studio-eyebrow">NATURAL LANGUAGE · SQL WORKSPACE</div>'
            '<h1>Ask anything about <span>your data.</span></h1>'
            '<p>Explore tables, get answers, and review SQL changes in one workspace.</p></section>')


def panel_heading(title: str, subtitle: str, icon: str) -> None:
    st.html(f'<div class="studio-panel-heading"><span class="studio-panel-icon">{svg_image(icon)}</span>'
            f'<h2>{title}</h2><span class="studio-panel-context">{subtitle}</span></div>')


def explorer_preview(title: str, description: str, *, illustrated: bool = False) -> None:
    artwork = svg_image(EXPLORER_ART, "studio-preview-art") if illustrated else ""
    st.html(f'<div class="studio-preview-empty">{artwork}<h3>{title}</h3><p>{description}</p></div>')
