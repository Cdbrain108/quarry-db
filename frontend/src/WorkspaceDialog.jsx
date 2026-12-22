import { useLayoutEffect, useRef } from 'react';
import { useWorkspaceLayer } from './workspaceNavigation.js';

export function WorkspaceDialog({ onDismiss, children, ...props }) {
  const ref = useRef(null);
  useWorkspaceLayer(true, onDismiss, true);
  useLayoutEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement;
    dialog.showModal();
    return () => {
      dialog.close();
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);

  return (
    <dialog
      {...props}
      ref={ref}
      onCancel={event => { event.preventDefault(); onDismiss(); }}
      onClick={event => {
        if (event.target !== ref.current) return;
        const { left, right, top, bottom } = ref.current.getBoundingClientRect();
        if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) onDismiss();
      }}
    >
      {children}
    </dialog>
  );
}
