import { useCallback, useEffect, useRef, useState } from "react";
import { LOCAL_STORAGE_KEYS } from "../config";

interface PanelWidths {
  left: number;
  right: number;
}

const DEFAULT_WIDTHS: PanelWidths = { left: 360, right: 410 };
const MIN_SIDE = 270;
const MAX_SIDE = 620;
const MIN_CENTER = 360;

function loadWidths(): PanelWidths {
  try {
    const raw = window.localStorage.getItem(LOCAL_STORAGE_KEYS.panelLayout);
    if (!raw) return DEFAULT_WIDTHS;
    const parsed = JSON.parse(raw) as Partial<PanelWidths>;
    return {
      left: typeof parsed.left === "number" ? Math.min(MAX_SIDE, Math.max(MIN_SIDE, parsed.left)) : DEFAULT_WIDTHS.left,
      right:
        typeof parsed.right === "number" ? Math.min(MAX_SIDE, Math.max(MIN_SIDE, parsed.right)) : DEFAULT_WIDTHS.right,
    };
  } catch {
    return DEFAULT_WIDTHS;
  }
}

export function useResizablePanels() {
  const [widths, setWidths] = useState<PanelWidths>(() => loadWidths());
  const draggingRef = useRef<"left" | "right" | null>(null);

  useEffect(() => {
    const onMouseMove = (e: MouseEvent) => {
      if (!draggingRef.current) return;
      const vw = window.innerWidth;
      if (draggingRef.current === "left") {
        setWidths((prev) => {
          const maxAllowed = Math.min(MAX_SIDE, vw - prev.right - MIN_CENTER);
          const nextLeft = Math.max(MIN_SIDE, Math.min(maxAllowed, e.clientX));
          return { ...prev, left: nextLeft };
        });
      } else if (draggingRef.current === "right") {
        setWidths((prev) => {
          const maxAllowed = Math.min(MAX_SIDE, vw - prev.left - MIN_CENTER);
          const nextRight = Math.max(MIN_SIDE, Math.min(maxAllowed, vw - e.clientX));
          return { ...prev, right: nextRight };
        });
      }
    };

    const onMouseUp = () => {
      if (!draggingRef.current) return;
      draggingRef.current = null;
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      setWidths((latest) => {
        try {
          window.localStorage.setItem(LOCAL_STORAGE_KEYS.panelLayout, JSON.stringify(latest));
        } catch {
          // ignore
        }
        return latest;
      });
    };

    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);
    return () => {
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
    };
  }, []);

  const startResizeLeft = useCallback(() => {
    draggingRef.current = "left";
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
  }, []);

  const startResizeRight = useCallback(() => {
    draggingRef.current = "right";
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
  }, []);

  return {
    leftWidth: widths.left,
    rightWidth: widths.right,
    startResizeLeft,
    startResizeRight,
  };
}
