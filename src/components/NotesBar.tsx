import { useEffect, useState } from "react";
import { errorMessage, getNote, Note, setNote } from "../api";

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
        <span className="links-label">Tags</span>
        {note.tags.map((t) => (
          <span key={t} className="tag">
            #{t}
            <button
              className="tag-remove"
              title={`Remove ${t}`}
              onClick={() => save({ ...note, note: draft, tags: note.tags.filter((x) => x !== t) })}
            >
              ×
            </button>
          </span>
        ))}
        <input
          className="tag-input"
          placeholder="Add tag"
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
            Add note
          </button>
        )}
        {error && <span className="error">{error}</span>}
      </div>
      {open && (
        <textarea
          className="note-input"
          placeholder="Notes about this file, e.g. where it came from or what to watch out for. Saved when you click away."
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={() => draft !== note.note && save({ ...note, note: draft })}
        />
      )}
    </div>
  );
}
