//! Pattern rules for LaTeX: the tables, figures and bibliographies a paper
//! pulls in. The PDF a `.tex` file compiles to is added by the index, since
//! it depends on the file's own name.

use std::sync::OnceLock;

use regex::Regex;

use super::{line_of, Access, FileRef};

/// Blank out `%` comments (but not `\%`), keeping offsets.
fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.split_inclusive('\n') {
        let b = line.as_bytes();
        let mut cut = None;
        for i in 0..b.len() {
            if b[i] == b'%' && (i == 0 || b[i - 1] != b'\\') {
                cut = Some(i);
                break;
            }
        }
        match cut {
            Some(i) => {
                out.push_str(&line[..i]);
                out.extend(line[i..].chars().map(|c| if c == '\n' { '\n' } else { ' ' }));
            }
            None => out.push_str(line),
        }
    }
    out
}

fn has_extension(name: &str) -> bool {
    name.rsplit(['/', '\\']).next().is_some_and(|n| n.contains('.'))
}

pub fn extract(src: &str) -> Vec<FileRef> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"\\(input|include|includegraphics|includepdf|bibliography|addbibresource|lstinputlisting|subfile)\*?\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}").unwrap()
    });
    static DEF: OnceLock<Regex> = OnceLock::new();
    let def = DEF.get_or_init(|| Regex::new(r"\\(?:(?:re)?newcommand\*?\s*\{?\\(\w+)\}?|def\s*\\(\w+))\s*\{([^{}]*)\}").unwrap());
    static GRAPHICSPATH: OnceLock<Regex> = OnceLock::new();
    let graphicspath = GRAPHICSPATH.get_or_init(|| Regex::new(r"\\graphicspath\s*\{\s*\{([^}]*)\}").unwrap());
    static MACRO: OnceLock<Regex> = OnceLock::new();
    let macro_use = MACRO.get_or_init(|| Regex::new(r"\\(\w+)").unwrap());
    let src = strip_comments(src);
    // Macros the document defines, for paths built from them (`\input{\tables/t1}`).
    let macros: std::collections::HashMap<String, String> =
        def.captures_iter(&src).map(|c| (c.get(1).or(c.get(2)).unwrap().as_str().to_string(), c[3].trim().to_string())).collect();
    // Where figures are looked for first.
    let figures = graphicspath.captures(&src).map(|c| c[1].trim().to_string()).filter(|g| !g.is_empty());
    let mut out = Vec::new();
    for c in re.captures_iter(&src) {
        let cmd = &c[1];
        let line = line_of(&src, c.get(0).unwrap().start());
        for name in c[2].split(',').map(str::trim).filter(|n| !n.is_empty()) {
            let mut name = name.to_string();
            for _ in 0..4 {
                let next = macro_use.replace_all(&name, |m: &regex::Captures| macros.get(&m[1]).cloned().unwrap_or_else(|| format!("{{{}}}", &m[1]))).into_owned();
                if next == name {
                    break;
                }
                name = next;
            }
            let name = name.as_str();
            let base = if cmd == "includegraphics" { figures.clone() } else { None };
            let target = match cmd {
                _ if has_extension(name) => name.to_string(),
                "input" | "include" | "subfile" => format!("{name}.tex"),
                "bibliography" => format!("{name}.bib"),
                "includegraphics" => format!("{name}.pdf"),
                _ => name.to_string(),
            };
            out.push(FileRef { access: Access::Read, line, target, base, partial: name.contains(['\\', '#', '{']) });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_inputs() {
        let src = r"\documentclass{article}
\input{tables/t1}
% \input{tables/old}
\begin{figure}\includegraphics[width=\textwidth]{figures/returns}\end{figure}
\includegraphics{figures/map.png} % 50\% of firms
\bibliography{refs,more}
";
        let got: Vec<_> = extract(src).into_iter().map(|r| (r.line, r.target)).collect();
        assert_eq!(
            got,
            [
                (2, "tables/t1.tex".to_string()),
                (4, "figures/returns.pdf".to_string()),
                (5, "figures/map.png".to_string()),
                (6, "refs.bib".to_string()),
                (6, "more.bib".to_string()),
            ]
        );
    }
}

#[cfg(test)]
mod macro_tests {
    use super::*;

    #[test]
    fn paths_from_macros_and_graphicspath() {
        let src = r"\newcommand{\tabs}{output/tables}
\def\figs{output/figures}
\graphicspath{{img/}}
\input{\tabs/t1}
\includegraphics{\figs/f1.png}
\includegraphics{logo}
\input{\unknown/t2}
";
        let got: Vec<(String, Option<String>, bool)> = extract(src).into_iter().map(|r| (r.target, r.base, r.partial)).collect();
        assert_eq!(
            got,
            [
                ("output/tables/t1.tex".to_string(), None, false),
                ("output/figures/f1.png".to_string(), Some("img/".to_string()), false),
                ("logo.pdf".to_string(), Some("img/".to_string()), false),
                ("{unknown}/t2.tex".to_string(), None, true),
            ]
        );
    }
}
