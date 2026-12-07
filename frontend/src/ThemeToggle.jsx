import { Moon, Sun } from 'lucide-react';

export function ThemeToggle({ theme, onToggle }) {
  const dark = theme === 'night';
  return (
    <button
      type="button"
      className={`theme-toggle${dark ? ' is-dark' : ''}`}
      role="switch"
      aria-checked={dark}
      aria-label="Dark theme"
      title={`Switch to ${dark ? 'light' : 'dark'} theme`}
      onClick={onToggle}
    >
      <span className="theme-toggle-track" aria-hidden="true">
        <span className="theme-toggle-option"><Sun size={14} /></span>
        <span className="theme-toggle-option"><Moon size={14} /></span>
        <span className="theme-toggle-thumb" />
      </span>
    </button>
  );
}
