import { useEffect, useRef, useState } from "react";
import { errorMessage, getNote, Note, setNote } from "../api";
import { t } from "../i18n";
import { useProject } from "../shell/project";

interface Props {
  path: string;
  /** Called after tags change, so tag lists can refresh. */
  onSaved?: () => void;
}

/** Change a file's tags and note as they are kept now, not as this view last read them: another view of the file
 * may have changed them since. */
const changeNote = async (path: string, change: (now: Note) => Note) => setNote(path, change(await getNote(path)));

/** Tags and a note for one file, kept in frds's index rather than the project. */
export default function NotesBar({ path, onSaved }: Props) {
  const { notesVersion } = useProject();
  const [note, setNoteState] = useState<Note | null>(null);
  const [draft, setDraft] = useState("");
  const [tagInput, setTagInput] = useState("");
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // A note typed and not yet saved (the box still has the caret) is saved as its tab closes or its file
  // changes: a box taken away is never left, so `onBlur` would not.
  const unsaved = useRef<string | null>(null);
  unsaved.current = note && draft !== note.note ? draft : null;
  useEffect(
    () => () => {
      const typed = unsaved.current;
      if (typed !== null) void changeNote(path, (now) => ({ ...now, note: typed })).catch(() => {});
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

  // Changed in another view of the file, or by tags given elsewhere: shown here too, but for a note being typed.
  useEffect(() => {
    let live = true;
    getNote(path)
      .then((n) => {
        if (!live) return;
        setNoteState((was) => was && n);
        if (unsaved.current === null) setDraft(n.note);
      })
      .catch(() => {});
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [notesVersion]);

  // The note typed, if any, is saved with whatever else changes.
  const save = async (change: (now: Note) => Note = (now) => now) => {
    const typed = unsaved.current;
    try {
      const saved = await changeNote(path, (now) => change(typed === null ? now : { ...now, note: typed }));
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
              onClick={() => save((now) => ({ ...now, tags: now.tags.filter((x) => x !== tag) }))}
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
              save((now) => ({ ...now, tags: [...now.tags, tagInput] }));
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
          onBlur={() => draft !== note.note && save()}
        />
      )}
    </div>
  );
}
