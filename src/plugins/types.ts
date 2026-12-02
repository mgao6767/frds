// The interface between frds and its plugins. Plugins import these types;
// the app implements them. See docs/plugins.md.

/** A run of text with a syntax class, as produced by highlighters. */
export interface Token {
  text: string;
  kind: "comment" | "string" | "number" | "keyword" | "plain";
}

export interface FileRef {
  path: string;
  name: string;
  /** Lower-case extension without the dot. */
  ext: string;
}

export interface ViewerContext {
  /** The file's contents. */
  readBytes(): Promise<Uint8Array>;
  readText(): Promise<string>;
  /** A URL for a file shipped inside the plugin's own folder. */
  assetUrl(relative: string): string;
  /** The app's current theme, and changes to it. */
  theme(): "light" | "dark";
  onThemeChange(listener: (theme: "light" | "dark") => void): () => void;
  /** Colour code with whichever highlighter handles the language, if any. */
  highlight(text: string, language: string): Token[][] | null;
  /** The language a file name suggests, e.g. "python" for x.py. */
  languageOf(path: string): string;
  /** Open another file in frds, optionally at a line. */
  openFile(path: string, line?: number): void;
  /** A line to scroll to, and lines to mark (where a script reads or writes). */
  focusLine: number | null;
  marks: Map<number, "read" | "write">;
  /**
   * Words to highlight, e.g. from the search that opened the file. Lower
   * case; may be empty. Added in frds 3.0.0; treat a missing value as empty.
   */
  find: string[];
  /**
   * The language frds shows, such as "en" or "zh-CN", for a viewer's own
   * words. Added in frds 3.0.0; treat a missing value as "en".
   */
  locale?: string;
  /**
   * Draw a fenced code block (such as ```mermaid) with the plugin that draws
   * its language, into `element`. Null when no plugin draws that language;
   * otherwise a promise that rejects if drawing fails, so the viewer can show
   * the code instead. Added in frds 3.0.0; treat a missing value as null.
   */
  renderBlock?(element: HTMLElement, language: string, source: string): Promise<void> | null;
}

export interface ViewerHandle {
  dispose(): void;
  /** Called when the app wants to show a different line of the same file. */
  setFocusLine?(line: number | null): void;
  /** Called when the words to highlight change. */
  setFind?(words: string[]): void;
}

export interface Viewer {
  id: string;
  title: string;
  /** Lower-case extensions without dots. */
  extensions: string[];
  /** Higher wins when several viewers handle an extension. Built-in viewers use 0. */
  priority?: number;
  mount(element: HTMLElement, file: FileRef, ctx: ViewerContext): ViewerHandle | Promise<ViewerHandle>;
}

export interface Highlighter {
  id: string;
  /** Language names it colours, e.g. "python". */
  languages: string[];
  /** File extensions that map to those languages, e.g. { py: "python" }. */
  extensions: Record<string, string>;
  highlight(text: string, language: string): Token[][];
}

/** Draws fenced code blocks of some languages in place of their code. */
export interface BlockRenderer {
  id: string;
  /** Lower-case language names as written after the fence, e.g. "mermaid". */
  languages: string[];
  /** Draw `source` into `element`. Throwing or rejecting shows the code instead. */
  render(element: HTMLElement, source: string, ctx: ViewerContext): void | Promise<void>;
}

export interface PluginApi {
  /** The running frds version, e.g. "3.0.0". */
  appVersion: string;
  registerViewer(viewer: Viewer): void;
  registerHighlighter(highlighter: Highlighter): void;
  /** Added in frds 3.0.0. */
  registerBlockRenderer(renderer: BlockRenderer): void;
}

/** What a plugin's main module exports. */
export interface PluginModule {
  activate(api: PluginApi): void | Promise<void>;
}
