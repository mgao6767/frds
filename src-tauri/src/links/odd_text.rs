//! Scripts as people write them: comments and strings in any language, a
//! file saved halfway through an edit. Every reader of scripts is given each
//! sample cut at every character, and with letters of more than one byte put
//! in at every place, and must never stop with a panic.

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::{extract_on, test_machine, Language};
use crate::syntax::{self, Lang};

const SAMPLES: &[(Language, Option<Lang>, &str)] = &[
    (
        Language::Python,
        Some(Lang::Python),
        "import os\nimport pandas as pd\nfrom pathlib import Path\nROOT = Path(__file__).parent / 'data'\nif os.name == 'nt':\n    base = r'C:\\x'\nelse:\n    base = os.environ['HOME']\nfor c in ['a', 'b']:\n    df = pd.read_csv(ROOT / f'{c}_raw.csv', sep=';')  # 注释\n    df.to_parquet(f\"{base}/out/{c}.parquet\")\nwith open(os.path.join(base, 'x.txt'), 'w') as f:\n    f.write('é')\ndef load(p):\n    return pd.read_stata(p)\nload('crsp.dta')\n",
    ),
    (
        Language::Stata,
        Some(Lang::Stata),
        "global root \"C:/proj\"\nlocal y 2020\nuse \"$root/data/crsp_`y'.dta\", clear\n* a comment ü\n/* block\n comment */ merge 1:1 permno using \"${root}/x.dta\"\nforeach v in a b {\n  import delimited \"raw/`v'.csv\", clear\n  save \"clean/`v'\", replace\n}\ndo \"code/02_build.do\"\nexport excel using \"out/t1.xlsx\" // fin\n",
    ),
    (
        Language::R,
        Some(Lang::R),
        "library(haven)\nroot <- here::here('data')\nx <- read_dta(file.path(root, \"crsp.dta\"))\nif (TRUE) { y <- readRDS('a.rds') } else { y <- NULL }\nfor (f in c('a', 'b')) write.csv(x, paste0('out/', f, '.csv'))\nlapply(files, function(f) read.csv(f))\nsource(\"02_build.R\") # 备注\n",
    ),
    (
        Language::Sas,
        None,
        "%let root = C:/proj;\nlibname raw \"&root./raw\";\ndata work.x; set raw.funda; run;\nproc import datafile=\"&root/in.csv\" out=y dbms=csv replace; run;\nproc export data=y outfile='out/y.xlsx' dbms=xlsx; run;\n/* ç */\n%include \"code/a.sas\";\n",
    ),
    (
        Language::Sql,
        Some(Lang::Sql),
        "CREATE OR REPLACE TABLE x AS SELECT * FROM read_csv('raw/a.csv');\n-- ß\nCOPY (SELECT * FROM 'data/b.parquet') TO 'out/c.parquet' (FORMAT parquet);\nCREATE VIEW \"v x\" AS SELECT 1;\n",
    ),
    (
        Language::Julia,
        Some(Lang::Julia),
        "using CSV, DataFrames\nconst ROOT = \"data\"\ndf = CSV.read(joinpath(ROOT, \"a.csv\"), DataFrame)\nif isfile(\"x\")\n  y = 1\nelseif false\n  y = 2\nelse\n  y = 3\nend\nCSV.write(\"$(ROOT)/out_$y.csv\", df) # ñ\n",
    ),
    (
        Language::Quarto,
        None,
        "---\ntitle: \"x\"\nformat:\n  pdf: default\n  html:\n    toc: true\n---\nProse read_csv(\"no.csv\") é\n```{r setup, include=FALSE}\n#| label: a\nd <- read.csv(\"a.csv\")\n```\n````md\n```{python}\n```\n````\n```{python}\n%time df = pd.read_csv(\"b.csv\")\n!python run.py\n```\n```{stata}\nuse \"c.dta\"\n```\n",
    ),
    (
        Language::Notebook,
        None,
        "{\"metadata\":{\"kernelspec\":{\"language\":\"python\"}},\"cells\":[{\"cell_type\":\"code\",\"source\":[\"%%stata\\n\",\"use \\\"a.dta\\\"\\n\"]},{\"cell_type\":\"code\",\"source\":\"%run b.py\\n%%R\\nx\"}]}",
    ),
    (
        Language::Tex,
        Some(Lang::Tex),
        "\\documentclass{article}\n\\newcommand{\\figs}{figures}\n\\begin{document}\n% 注释\n\\input{sections/intro}\n\\includegraphics[width=\\linewidth]{\\figs/fig1.pdf}\n\\bibliography{refs}\n\\end{document}\n",
    ),
];

/// Every place in `s` between characters.
fn boundaries(s: &str) -> impl Iterator<Item = usize> + '_ {
    s.char_indices().map(|(i, _)| i).chain([s.len()])
}

#[test]
fn scripts_with_any_text_and_cut_anywhere_are_read_without_panics() {
    let machine = test_machine();
    let mut panics = Vec::new();
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    for (lang, syn, src) in SAMPLES {
        let mut tries: Vec<String> = boundaries(src).map(|i| src[..i].to_string()).collect();
        for (k, i) in boundaries(src).enumerate() {
            let odd = ["é", "注", "😀", "\u{200b}", "ß"][k % 5];
            tries.push(format!("{}{odd}{}", &src[..i], &src[i..]));
        }
        for t in tries {
            let ok = catch_unwind(AssertUnwindSafe(|| {
                let _ = extract_on(*lang, &t, Some(&machine));
                let _ = extract_on(*lang, &t, None);
                if let Some(l) = syn {
                    let _ = syntax::read(*l, &t);
                }
            }));
            if ok.is_err() {
                panics.push(format!("{lang:?}: {t:?}"));
            }
        }
    }
    std::panic::set_hook(quiet);
    assert!(panics.is_empty(), "{} panics, the first:\n{}", panics.len(), panics.iter().take(5).cloned().collect::<Vec<_>>().join("\n"));
}
