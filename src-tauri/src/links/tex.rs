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
    let src = strip_comments(src);
    let mut out = Vec::new();
    for c in re.captures_iter(&src) {
        let cmd = &c[1];
        let line = line_of(&src, c.get(0).unwrap().start());
        for name in c[2].split(',').map(str::trim).filter(|n| !n.is_empty()) {
            let target = match cmd {
                _ if has_extension(name) => name.to_string(),
                "input" | "include" | "subfile" => format!("{name}.tex"),
                "bibliography" => format!("{name}.bib"),
                "includegraphics" => format!("{name}.pdf"),
                _ => name.to_string(),
            };
            out.push(FileRef { access: Access::Read, line, target, base: None, partial: name.contains(['\\', '#']) });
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
