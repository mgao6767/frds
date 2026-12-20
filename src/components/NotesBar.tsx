import { useEffect, useRef, useState } from "react";
import { errorMessage, getNote, Note, setNote } from "../api";
import { t } from "../i18n";

interface Props {
  path: string;
  /** Called after tags change, so tag lists can refresh. */
  onSaved?: () => void;
}

/** Tags and a note for one file, kept in frds's index rather than the project. */
export default function NotesBar({ path, onSaved }: Props) {
  const [note, setNoteState] = useState<Note | null>(null);
  const [draft, setDraft] = useState("");
  const [tagInput, setTagInput] = useState("");
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // A note typed and not yet saved (the box still has the caret) is saved as its tab closes or its file
  // changes: a box taken away is never left, so `onBlur` would not.
  const unsaved = useRef<Note | null>(null);
  unsaved.current = note && draft !== note.note ? { ...note, note: draft } : null;
  useEffect(
    () => () => {
      if (unsaved.current) void setNote(path, unsaved.current).catch(() => {});
      unsaved.current = null;
    },
    [path],
  );

  useEffect(() => {
    let live = true;
    setNoteState(null);
    getNote(path)
      .then((n) => {
        if (!live) return;
        setNoteState(n);
        setDraft(n.note);
        setOpen(n.note.length > 0);
      })
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [path]);

  const save = async (next: Note) => {
    try {
      const saved = await setNote(path, next);
      setNoteState(saved);
      setDraft(saved.note);
      setError(null);
      onSaved?.();
    } catch (e) {
      setError(errorMessage(e));
    }
  };

  if (!note) return null;
  return (
    <div className="notes-bar">
      <div className="links-row">
        <span className="links-label">{t("files.notes.tags")}</span>
        {note.tags.map((tag) => (
          <span key={tag} className="tag">
            #{tag}
            <button
              className="tag-remove"
              title={t("files.notes.removeTag", tag)}
              onClick={() => save({ ...note, note: draft, tags: note.tags.filter((x) => x !== tag) })}
            >
              ×
            </button>
          </span>
        ))}
        <input
          className="tag-input"
          placeholder={t("files.notes.addTag")}
          value={tagInput}
          onChange={(e) => setTagInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && tagInput.trim()) {
              save({ ...note, note: draft, tags: [...note.tags, tagInput] });
              setTagInput("");
            }
          }}
          spellCheck={false}
        />
        {!open && (
          <button className="link" onClick={() => setOpen(true)}>
            {t("files.notes.addNote")}
          </button>
        )}
        {error && <span className="error">{error}</span>}
      </div>
      {open && (
        <textarea
          className="note-input"
          placeholder={t("files.notes.placeholder")}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={() => draft !== note.note && save({ ...note, note: draft })}
        />
      )}
    </div>
  );
}
